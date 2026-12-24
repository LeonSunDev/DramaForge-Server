import hashlib
import hmac
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import anyio
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.api.v1.images import submit_image
from app.api.v1.postprocessing import (
    FaceFixRequest, FaceMaskRequest, SeedVR2Request, submit_face_fix, submit_face_mask, submit_seedvr2,
)
from app.api.v1.videos import submit_video
from app.config.settings import settings
from app.database import (
    Asset,
    AssetDerivation,
    Job,
    JobInputAsset,
    JobOutputAsset,
    ModelRecord,
    Session,
    engine,
    init_db,
)
from app.database.revisions import assert_database_current
from app.engines.base import EngineRegistry, MockEngine
from app.engines.face_mask import FaceMaskEngine, face_mask_available, face_mask_config
from app.engines.tela.capabilities import installation_status
from app.engines.tela.models.catalog import H3Catalog, H3Engine, load_model_profiles
from app.engines.tela.models.h3_image import ImageRequest
from app.engines.tela.models.h3_video import VideoRequest
from app.engines.tela.models.postprocessing import upscaler_profiles
from app.engines.tela.progress import read_attempt_log
from app.gpu.leases import LeaseStore
from app.gpu.manager import GpuManager, lease_info
from app.gpu.monitor import GpuMonitor, NvmlMonitor
from app.media.types import MediaMetadata
from app.media.validator import MediaValidationError
from app.services.asset_service import AssetService, PublishedAsset
from app.storage.maintenance import StorageLock
from app.tasks.runner import CancellationUnsupported, JobRunner
from app.tasks.service import JobConflict, JobNotFound, JobService
from app.tasks.state import JOB_STATES

logging.basicConfig(level=settings.log_level.upper(), format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger('dramaforge')
bearer_auth = HTTPBearer(auto_error=False)


def safe_name(name: str) -> str:
    return Path(name).name[:255]


async def require_auth(
    authorization: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_auth)],
) -> None:
    expected = settings.api_key
    if not expected or authorization is None:
        raise HTTPException(401, 'Bearer API key required', headers={'WWW-Authenticate': 'Bearer'})
    if not hmac.compare_digest(authorization.credentials.encode(), expected.encode()):
        raise HTTPException(401, 'Invalid API key', headers={'WWW-Authenticate': 'Bearer'})


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate_service_key()
    settings.storage_root.mkdir(parents=True, exist_ok=True)
    storage_lock = StorageLock(settings.storage_root)
    if not storage_lock.acquire():
        raise RuntimeError('Storage is already in use by another DramaForge-Server or maintenance process')
    app.state.storage_lock = storage_lock
    try:
        if settings.environment == 'test':
            await init_db()
        await assert_database_current(engine)
        gpu = GpuManager(
            settings.gpu,
            app.state.gpu_monitor,
            LeaseStore(Session, settings.gpu.lease_timeout_seconds),
            settings.gpu.lock_directory or (settings.storage_root.resolve() / 'runtime' / 'gpu-locks'),
        )
        await gpu.recover()
        app.state.gpu = gpu
        job_service = JobService(Session)
        await job_service.recover_incomplete()
        app.state.engines = EngineRegistry()
        app.state.engines.register(FaceMaskEngine(settings.ffmpeg_binary, settings.face_masks))
        if settings.environment in {'development', 'test'}:
            app.state.engines.register(MockEngine())
        h3_models = await anyio.to_thread.run_sync(load_model_profiles, settings.tela.models_file)
        seedvr2_models = await anyio.to_thread.run_sync(upscaler_profiles, settings.tela.models_file)
        app.state.h3_catalog = catalog = H3Catalog(
            settings.tela, gpu, h3_models, upscalers=seedvr2_models,
            secrets=(settings.api_key, settings.database_url, settings.tela_url),
        )
        tela_engine = H3Engine(catalog)
        if settings.tela.enabled and any(
            model.enabled for model in (*h3_models.values(), *seedvr2_models.values())
        ):
            app.state.engines.register(tela_engine)
        app.state.scheduler = JobRunner(
            Session,
            app.state.engines,
            settings.storage_root,
            poll_interval=settings.scheduler_poll_interval_seconds,
            execution_timeout=settings.job_execution_timeout_seconds,
            gpu_manager=gpu,
        )
        app.state.scheduler.start()
    except BaseException:
        storage_lock.release()
        raise
    try:
        yield
    finally:
        try:
            try:
                await app.state.scheduler.stop(settings.scheduler_shutdown_timeout_seconds)
            finally:
                await engine.dispose()
        finally:
            storage_lock.release()


def create_app(*, gpu_monitor: GpuMonitor | None = None) -> FastAPI:
    if gpu_monitor is not None and settings.environment != 'test':
        raise ValueError('GPU monitor overrides are available only in the test environment')
    app = FastAPI(title='DramaForge-Server', version='0.1.0', lifespan=lifespan)
    app.state.gpu_monitor = gpu_monitor or NvmlMonitor(settings.gpu.monitor_interval_seconds)
    @app.middleware('http')
    async def request_id(request: Request, call_next):
        rid = request.headers.get('X-Request-ID') or str(uuid.uuid4()); request.state.request_id = rid
        response = await call_next(request); response.headers['X-Request-ID'] = rid
        return response
    @app.get('/health')
    async def health(): return {'status': 'ok'}
    @app.get('/ready')
    async def ready():
        scheduler: JobRunner = app.state.scheduler
        if scheduler.task is None or scheduler.task.done():
            raise HTTPException(503, 'Scheduler is not running')
        try:
            async with engine.connect() as connection:
                await connection.execute(text('SELECT 1'))
        except SQLAlchemyError as exc:
            raise HTTPException(503, 'Database is unavailable') from exc
        return {'status': 'ready'}
    @app.get('/v1/system/info', dependencies=[Depends(require_auth)])
    async def info(): return {'name': 'DramaForge-Server', 'version': app.version, 'environment': settings.environment}
    @app.get('/v1/capabilities', dependencies=[Depends(require_auth)])
    async def caps():
        registry: EngineRegistry = app.state.engines
        gpu_monitor: GpuMonitor = app.state.gpu_monitor
        sample = await gpu_monitor.snapshot()
        catalog: H3Catalog = app.state.h3_catalog
        h3_models = await catalog.describe_all()
        images = [row for row in h3_models if row['family'] == 'h3-image']
        videos = [row for row in h3_models if row['family'] in {'h3-fl2va', 'h3-ref2va'}]
        upscalers = [row for row in h3_models if row['family'] == 'seedvr2']
        inference_available = any(row['availability'] == 'available' for row in h3_models)
        masks_available = await anyio.to_thread.run_sync(face_mask_available, settings.ffmpeg_binary, settings.face_masks)

        def execution_state(rows: list[dict[str, Any]]) -> str:
            return 'available' if any(row['availability'] == 'available' for row in rows) else (
                'unavailable' if rows else 'not_implemented'
            )
        return {
            'engines': registry.names(),
            'engine_capabilities': {name: registry.get(name).capabilities() for name in registry.names()},
            'tela': await present_tela(h3_models),
            'h3_image': {'implemented': True, 'documented': True, 'models': images},
            'h3_video': {'implemented': True, 'documented': True, 'models': videos},
            'video_postprocessing': {
                'h3_face_fix': 'implemented', 'seedvr2': 'implemented', 'models': upscalers,
                'face_masks': {'implemented': True, 'available': masks_available,
                               'detector': face_mask_config(settings.face_masks)['detector']},
            },
            'gpu': {
                'available': sample.nvml_available and bool(sample.devices),
                'scheduler_enabled': settings.gpu.enabled, 'inference_available': inference_available,
            },
            'features': {
                'media_assets': 'implemented', 'single_range_download': 'implemented',
                'durable_jobs': 'implemented', 'exclusive_gpu_scheduling': 'implemented',
                'tela_cli_executor': 'implemented', 'h3_image_api': 'implemented', 'h3_video_api': 'implemented',
                'h3_face_fix_api': 'implemented', 'seedvr2_video_upscaler': 'implemented',
                'video_face_tracking': 'implemented', 'temporal_face_masks': 'implemented',
            },
            'execution': {
                'mock': 'available' if 'mock' in registry.names() else 'disabled',
                'tela': execution_state(images + videos + upscalers), 'h3_image': execution_state(images),
                'h3_video': execution_state(videos),
                'h3_face_fix': execution_state([row for row in videos if row['family'] == 'h3-ref2va']),
                'seedvr2': execution_state(upscalers),
                'face_masks': 'available' if masks_available else 'unavailable',
            },
            'validation': {
                'gpu_hardware': 'detected' if sample.nvml_available and sample.devices else 'unavailable',
                'tela_integration': 'configured' if inference_available else 'unavailable',
            },
        }
    async def present_tela(h3_models: list[dict[str, Any]]) -> dict[str, Any]:
        status = await anyio.to_thread.run_sync(installation_status, settings.tela)
        status['h3_image_models'] = [row for row in h3_models if row['family'] == 'h3-image']
        status['h3_video_models'] = [row for row in h3_models if row['family'] in {'h3-fl2va', 'h3-ref2va'}]
        status['upscaler_models'] = [row for row in h3_models if row['family'] == 'seedvr2']
        if h3_models:
            status['operation_mapping'] = 'implemented'
        if any(row['availability'] == 'available' for row in h3_models):
            status.update(available=True, status='available', reason=None, runtime_inference='not_tracked')
        return status

    @app.get('/v1/engines/tela/status', dependencies=[Depends(require_auth)])
    async def tela_status():
        monitor: GpuMonitor = app.state.gpu_monitor
        sample = await monitor.snapshot()
        catalog: H3Catalog = app.state.h3_catalog
        return {
            **await present_tela(await catalog.describe_all()),
            'gpu_available': sample.nvml_available and bool(sample.devices),
        }
    @app.get('/v1/gpu/status', dependencies=[Depends(require_auth)])
    async def gpu():
        manager: GpuManager = app.state.gpu
        return await manager.status()
    @app.get('/v1/gpu/leases', dependencies=[Depends(require_auth)])
    async def gpu_leases(
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=100),
    ):
        manager: GpuManager = app.state.gpu
        return {'data': [lease_info(row) for row in await manager.leases.list(offset=offset, limit=limit)]}
    @app.get('/v1/storage/status', dependencies=[Depends(require_auth)])
    async def storage_status():
        usage = shutil.disk_usage(settings.storage_root)
        return {'total_bytes': usage.total, 'used_bytes': usage.used, 'free_bytes': usage.free, 'used_percent': round(usage.used / usage.total * 100, 2) if usage.total else 0}
    @app.get('/v1/models', dependencies=[Depends(require_auth)])
    async def models():
        catalog: H3Catalog = app.state.h3_catalog
        h3_models = await catalog.describe_all()
        async with Session() as db:
            rows = await db.scalars(select(ModelRecord))
            configured_ids = set(catalog.models) | set(catalog.upscalers)
            return {'data': h3_models + [present_model(row) for row in rows if row.id not in configured_ids]}

    def present_model(row: ModelRecord) -> dict[str, Any]:
        registry: EngineRegistry = app.state.engines
        return {
            'id': row.id, 'name': row.name, 'engine': row.engine, 'tasks': row.tasks,
            'availability': row.availability if (
                row.engine in registry.names() and row.engine != 'tela'
            ) else 'unavailable',
        }
    @app.get('/v1/models/{model_id}', dependencies=[Depends(require_auth)])
    async def model(model_id: str):
        catalog: H3Catalog = app.state.h3_catalog
        if model_id in catalog.models:
            return await catalog.describe(catalog.models[model_id])
        if model_id in catalog.upscalers:
            return await catalog.describe_upscaler(catalog.upscalers[model_id])
        async with Session() as db:
            row = await db.get(ModelRecord, model_id)
            if not row: raise HTTPException(404, 'Model not found')
            return present_model(row)
    @app.post('/v1/assets', dependencies=[Depends(require_auth)])
    async def upload(request: Request, file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
        root = settings.storage_root.resolve()
        tmpdir = root / 'temp'
        tmpdir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < settings.min_free_bytes:
            raise HTTPException(507, detail={'code': 'STORAGE_CAPACITY_EXCEEDED', 'message': 'Storage free space is below configured minimum'})
        tmp = tmpdir / f'{uuid.uuid4()}.upload'
        digest = hashlib.sha256()
        size = 0
        try:
            with tmp.open('xb') as output:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise HTTPException(413, detail={'code': 'FILE_TOO_LARGE', 'message': 'Upload exceeds configured limit'})
                    digest.update(chunk)
                    output.write(chunk)
            async with Session() as db:
                service = AssetService(db)
                published = None
                try:
                    async with db.begin():
                        published = await service.publish_file(tmp, safe_name(file.filename or 'upload'), file.content_type, sha256=digest.hexdigest(), size=size)
                except MediaValidationError as exc:
                    codes = {'FILE_TOO_LARGE': 413, 'UNSUPPORTED_MEDIA_TYPE': 415, 'MEDIA_TOOL_UNAVAILABLE': 503, 'MEDIA_PROBE_TIMEOUT': 504}
                    raise HTTPException(codes.get(exc.code, 422), detail={'code': exc.code, 'message': str(exc)}) from exc
                except IntegrityError:
                    await db.rollback()
                    if published is not None and published.created and published.target_path is not None:
                        published.target_path.unlink(missing_ok=True)
                    async with Session() as retry_db:
                        winner = (await retry_db.execute(select(Asset).where(Asset.sha256 == digest.hexdigest()))).scalar_one_or_none()
                        if winner is not None and Path(winner.path).is_file():
                            published = PublishedAsset(winner, MediaMetadata.model_validate(winner.metadata_json), False)
                        else:
                            raise HTTPException(500, detail={'code': 'STORAGE_WRITE_FAILED', 'message': 'Asset registration conflict'})
                except SQLAlchemyError as exc:
                    await db.rollback()
                    if published is not None and published.created and published.target_path is not None:
                        published.target_path.unlink(missing_ok=True)
                    logger.exception('asset database commit failed request_id=%s', getattr(request.state, 'request_id', 'unknown'))
                    raise HTTPException(500, detail={'code': 'STORAGE_WRITE_FAILED', 'message': 'Asset registration failed'}) from exc
                asset = published.asset
                if not Path(asset.path).is_file():
                    raise HTTPException(500, detail={'code': 'STORAGE_WRITE_FAILED', 'message': 'Published asset unavailable'})
                if not published.created:
                    return {'id': asset.id, 'sha256': asset.sha256, 'deduplicated': True}
                return {'id': asset.id, 'asset_type': asset.metadata_json.get('media_type'), 'original_filename': asset.filename, 'mime_type': asset.media_type, 'size_bytes': asset.size, 'sha256': asset.sha256, 'validation_status': asset.validation_status, 'validation_level': asset.validation_level, 'metadata': asset.metadata_json}
        except OSError as exc:
            raise HTTPException(500, detail={'code': 'STORAGE_WRITE_FAILED', 'message': 'Unable to store upload'}) from exc
        finally:
            tmp.unlink(missing_ok=True)
    @app.get('/v1/assets/{asset_id}', dependencies=[Depends(require_auth)])
    async def asset_info(asset_id: str):
        async with Session() as db:
            a=await db.get(Asset,asset_id)
            if not a: raise HTTPException(404,'Asset not found')
            return {'id':a.id,'filename':a.filename,'media_type':a.media_type,'size':a.size,'sha256':a.sha256,'protected':a.protected,'asset_type':a.metadata_json.get('media_type'),'validation_status':a.validation_status,'validation_level':a.validation_level,'metadata':a.metadata_json}
    @app.get('/v1/assets/{asset_id}/content', dependencies=[Depends(require_auth)])
    async def asset_content(asset_id: str, request: Request):
        async with Session() as db:
            a=await db.get(Asset,asset_id)
            if not a or not Path(a.path).is_file(): raise HTTPException(404,'Asset not found')
            root = (settings.storage_root / 'assets').resolve()
            path = Path(a.path).resolve()
            if root not in path.parents:
                raise HTTPException(404, 'Asset not found')
            size = path.stat().st_size
            range_header = request.headers.get('range')
            headers = {'Accept-Ranges': 'bytes'}
            if not range_header:
                return FileResponse(path, media_type=a.media_type, filename=a.filename, headers=headers)
            try:
                unit, range_value = range_header.split('=', 1)
                if unit != 'bytes' or ',' in range_value:
                    raise ValueError
                first, last = range_value.split('-', 1)
                if first == '':
                    suffix = int(last)
                    if suffix <= 0:
                        raise ValueError
                    start, end = max(size - suffix, 0), size - 1
                else:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                if start < 0 or start >= size or end < start:
                    raise ValueError
            except (ValueError, IndexError):
                return StreamingResponse(iter(()), status_code=416, headers={'Content-Range': f'bytes */{size}', 'Accept-Ranges': 'bytes'})
            def body():
                with path.open('rb') as source:
                    source.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = source.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk
            return StreamingResponse(body(), status_code=206, media_type=a.media_type, headers={'Accept-Ranges': 'bytes', 'Content-Range': f'bytes {start}-{end}/{size}', 'Content-Length': str(end - start + 1), 'Content-Disposition': FileResponse(path, filename=a.filename).headers['content-disposition']})
    @app.delete('/v1/assets/{asset_id}', dependencies=[Depends(require_auth)])
    async def asset_delete(asset_id: str):
        async with Session() as db:
            # Serialize the reference check and deletion against job submission and publication.
            await db.execute(update(Asset).where(Asset.id == asset_id).values(id=Asset.id))
            a=await db.get(Asset,asset_id)
            if not a: raise HTTPException(404,'Asset not found')
            if a.protected: raise HTTPException(409,'Original assets are protected')
            derivations = await db.execute(select(AssetDerivation).where((AssetDerivation.source_asset_id == asset_id) | (AssetDerivation.derived_asset_id == asset_id)))
            if derivations.first(): raise HTTPException(409, detail={'code': 'ASSET_REFERENCED', 'message': 'Asset has derivation references'})
            job_asset_refs = await db.execute(
                select(JobInputAsset.job_id)
                .where(JobInputAsset.asset_id == asset_id)
                .limit(1)
            )
            output_refs = await db.execute(
                select(JobOutputAsset.job_id)
                .where(JobOutputAsset.asset_id == asset_id)
                .limit(1)
            )
            if job_asset_refs.first() or output_refs.first():
                raise HTTPException(409, detail={'code': 'ASSET_IN_USE', 'message': 'Asset is referenced by a job'})
            legacy_ref = await db.scalar(select(Job.id).where(
                (Job.source_asset_id == asset_id) | (Job.output_asset_id == asset_id)
            ).limit(1))
            if legacy_ref is not None:
                raise HTTPException(409, detail={'code': 'ASSET_IN_USE', 'message': 'Asset is referenced by a job'})
            safe_root = (settings.storage_root / 'assets').resolve()
            safe_path = Path(a.path).resolve()
            if safe_root not in safe_path.parents: raise HTTPException(404, 'Asset not found')
            await db.delete(a)
            await db.commit()
            try:
                safe_path.unlink(missing_ok=True)
            except OSError:
                logger.exception('could not unlink deleted asset id=%s', asset_id)
            return {'deleted': True}
    @app.get('/v1/assets/{asset_id}/derivations', dependencies=[Depends(require_auth)])
    async def asset_derivations(asset_id: str):
        async with Session() as db:
            if await db.get(Asset, asset_id) is None: raise HTTPException(404, 'Asset not found')
            rows = await AssetService(db).get_derivations(asset_id)
            return {'asset_id': asset_id, 'items': [{'id': r.id, 'source_asset_id': r.source_asset_id, 'derived_asset_id': r.derived_asset_id, 'derivation_type': r.kind, 'job_id': r.job_id, 'parameters': r.parameters} for r in rows]}
    @app.get('/v1/assets/{asset_id}/sources', dependencies=[Depends(require_auth)])
    async def asset_sources(asset_id: str):
        async with Session() as db:
            if await db.get(Asset, asset_id) is None: raise HTTPException(404, 'Asset not found')
            rows = await AssetService(db).get_sources(asset_id)
            return {'asset_id': asset_id, 'items': [{'id': r.id, 'source_asset_id': r.source_asset_id, 'derived_asset_id': r.derived_asset_id, 'derivation_type': r.kind, 'job_id': r.job_id, 'parameters': r.parameters} for r in rows]}
    @app.post('/v1/images/generations', status_code=202, dependencies=[Depends(require_auth)])
    async def generate_image(
        body: ImageRequest,
        idempotency_key: str | None = Header(default=None, alias='Idempotency-Key', min_length=1, max_length=255),
    ) -> dict[str, Any]:
        return await submit_image(app.state.h3_catalog, Session, settings.storage_root, body, idempotency_key)

    @app.post('/v1/videos/generations', status_code=202, dependencies=[Depends(require_auth)])
    async def generate_video(
        body: VideoRequest,
        idempotency_key: str | None = Header(default=None, alias='Idempotency-Key', min_length=1, max_length=255),
    ) -> dict[str, Any]:
        return await submit_video(app.state.h3_catalog, Session, settings.storage_root, body, idempotency_key)

    @app.post('/v1/videos/face-fix', status_code=202, dependencies=[Depends(require_auth)])
    async def face_fix(
        body: FaceFixRequest,
        idempotency_key: str | None = Header(default=None, alias='Idempotency-Key', min_length=1, max_length=255),
    ) -> dict[str, object]:
        return await submit_face_fix(app.state.h3_catalog, Session, settings.storage_root, body, idempotency_key)

    @app.post('/v1/videos/face-masks', status_code=202, dependencies=[Depends(require_auth)])
    async def generate_face_mask(
        body: FaceMaskRequest,
        idempotency_key: str | None = Header(default=None, alias='Idempotency-Key', min_length=1, max_length=255),
    ) -> dict[str, object]:
        return await submit_face_mask(
            Session, settings.storage_root, settings.ffmpeg_binary, settings.face_masks, body, idempotency_key,
        )

    @app.post('/v1/videos/upscale', status_code=202, dependencies=[Depends(require_auth)])
    async def upscale_video(
        body: SeedVR2Request,
        idempotency_key: str | None = Header(default=None, alias='Idempotency-Key', min_length=1, max_length=255),
    ) -> dict[str, object]:
        return await submit_seedvr2(app.state.h3_catalog, Session, settings.storage_root, body, idempotency_key)

    @app.post('/v1/dev/mock-jobs', dependencies=[Depends(require_auth)])
    async def submit(
        body: dict[str, Any],
        idempotency_key: str | None = Header(default=None, alias='Idempotency-Key', min_length=1, max_length=255),
    ):
        if settings.environment not in {'development','test'}: raise HTTPException(404,'Not found')
        parameters = body.get('parameters', {})
        input_asset_ids = body.get('input_asset_ids', [])
        priority = body.get('priority', 0)
        job_type = body.get('job_type', body.get('type', 'mock'))
        model_id = body.get('model_id', 'mock-test-only')
        engine_id = body.get('engine_id', 'mock')
        if not isinstance(parameters, dict) or not isinstance(input_asset_ids, list):
            raise HTTPException(422, detail={'code': 'INVALID_JOB_REQUEST', 'message': 'parameters and input_asset_ids have invalid types'})
        if len(input_asset_ids) > 100 or not all(isinstance(asset_id, str) and asset_id for asset_id in input_asset_ids):
            raise HTTPException(422, detail={'code': 'INVALID_JOB_REQUEST', 'message': 'input_asset_ids must contain strings'})
        if isinstance(priority, bool) or not isinstance(priority, int) or not -1000 <= priority <= 1000:
            raise HTTPException(422, detail={'code': 'INVALID_JOB_REQUEST', 'message': 'priority must be an integer from -1000 to 1000'})
        if not all(isinstance(value, str) and value for value in (job_type, model_id, engine_id)):
            raise HTTPException(422, detail={'code': 'INVALID_JOB_REQUEST', 'message': 'job_type, model_id and engine_id must be non-empty strings'})
        if engine_id != 'mock':
            raise HTTPException(422, detail={'code': 'ENGINE_UNAVAILABLE', 'message': 'Only the development MockEngine is available'})
        try:
            created = await JobService(Session).create(
                job_type=job_type,
                model_id=model_id,
                engine_id=engine_id,
                priority=priority,
                input_asset_ids=input_asset_ids,
                parameters=parameters,
                idempotency_key=idempotency_key,
                model_config=MockEngine().capabilities(),
            )
        except JobConflict as exc:
            raise HTTPException(409, detail={'code': 'IDEMPOTENCY_CONFLICT', 'message': str(exc)}) from exc
        except JobNotFound as exc:
            raise HTTPException(404, detail={'code': 'INPUT_ASSET_NOT_FOUND', 'message': str(exc)}) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, detail={'code': 'INVALID_JOB_REQUEST', 'message': 'Job parameters must be finite JSON values'}) from exc
        job = created.job
        return {
            'id': job.id,
            'job_id': job.id,
            'type': job.type,
            'status': job.status,
            'progress': job.progress,
            'idempotent_reuse': created.reused,
        }
    @app.get('/v1/jobs', dependencies=[Depends(require_auth)])
    async def jobs(
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=100),
        status: str | None = Query(default=None),
    ):
        if status is not None and status not in JOB_STATES:
            raise HTTPException(422, detail={'code': 'INVALID_JOB_STATUS', 'message': 'Unknown job status'})
        service = JobService(Session)
        rows = await service.page(offset=offset, limit=limit, status=status)
        return {'data': [
            {
                'id': job.id,
                'job_id': job.id,
                'type': job.type,
                'job_type': job.type,
                'model_id': job.model_id,
                'engine_id': job.engine_id,
                'status': job.status,
                'priority': job.priority,
                'progress': job.progress,
                'current_stage': job.current_stage,
                'output_asset_id': job.output_asset_id,
                'created_at': job.created_at.isoformat() if job.created_at else None,
            }
            for job in rows
        ]}
    @app.get('/v1/jobs/{job_id}', dependencies=[Depends(require_auth)])
    async def job_info(job_id: str):
        service = JobService(Session)
        job = await service.get(job_id)
        if job is None:
            raise HTTPException(404, 'Job not found')
        return {
            'id': job.id,
            'job_id': job.id,
            'type': job.type,
            'job_type': job.type,
            'model_id': job.model_id,
            'engine_id': job.engine_id,
            'status': job.status,
            'priority': job.priority,
            'progress': job.progress,
            'current_stage': job.current_stage,
            'input_asset_ids': await service.input_asset_ids(job_id),
            'parameters': job.parameters,
            'output_asset_ids': await service.output_asset_ids(job_id) if job.output_asset_id else [],
            'output_asset_id': job.output_asset_id,
            'error': job.error,
            'error_code': job.error_code,
            'error_message': job.error_message,
            'attempts': job.attempts,
            'created_at': job.created_at.isoformat() if job.created_at else None,
            'started_at': job.started_at.isoformat() if job.started_at else None,
            'finished_at': job.finished_at.isoformat() if job.finished_at else None,
            'updated_at': job.updated_at.isoformat() if job.updated_at else None,
            'cancel_requested_at': job.cancel_requested_at.isoformat() if job.cancel_requested_at else None,
        }
    @app.get('/v1/jobs/{job_id}/logs', dependencies=[Depends(require_auth)])
    async def job_logs(job_id: str):
        service = JobService(Session)
        job = await service.get(job_id)
        if job is None:
            raise HTTPException(404, 'Job not found')
        data = [
            {'status': event.status, 'message': event.message, 'created_at': event.created_at.isoformat()}
            for event in await service.events(job_id)
        ]
        result: dict[str, Any] = {'data': data}
        if job.engine_id == 'tela':
            logs = []
            for attempt in (await service.attempts(job_id))[-5:]:
                log = await anyio.to_thread.run_sync(
                    read_attempt_log, settings.storage_root, job.id, attempt.id,
                    min(65536, settings.tela.log_buffer_bytes),
                )
                if log is not None:
                    logs.append({'attempt_id': attempt.id, **log})
            result['tela_logs'] = logs
        return result
    @app.get('/v1/jobs/{job_id}/attempts', dependencies=[Depends(require_auth)])
    async def job_attempts(job_id: str):
        service = JobService(Session)
        if await service.get(job_id) is None:
            raise HTTPException(404, 'Job not found')
        return {'data': [
            {
                'attempt_id': attempt.id,
                'attempt_number': attempt.attempt_number,
                'worker_id': attempt.worker_id,
                'status': attempt.status,
                'heartbeat_at': attempt.heartbeat_at.isoformat() if attempt.heartbeat_at else None,
                'started_at': attempt.started_at.isoformat(),
                'finished_at': attempt.finished_at.isoformat() if attempt.finished_at else None,
                'error_code': attempt.error_code,
                'error_message': attempt.error_message,
                'output_asset_ids': attempt.output_asset_ids,
                'result_metadata': attempt.result_metadata,
                'safe_to_retry': attempt.safe_to_retry,
            }
            for attempt in await service.attempts(job_id)
        ]}
    @app.post('/v1/jobs/{job_id}/cancel', dependencies=[Depends(require_auth)])
    async def cancel(job_id: str):
        if await JobService(Session).get(job_id) is None:
            raise HTTPException(404, 'Job not found')
        try:
            status = await app.state.scheduler.cancel(job_id)
        except CancellationUnsupported as exc:
            raise HTTPException(409, detail={'code': 'CANCELLATION_UNSUPPORTED', 'message': str(exc)}) from exc
        except JobConflict as exc:
            raise HTTPException(409, detail={'code': 'JOB_NOT_CANCELABLE', 'message': str(exc)}) from exc
        return {'id': job_id, 'status': status}
    @app.post('/v1/jobs/{job_id}/retry', dependencies=[Depends(require_auth)])
    async def retry(job_id: str):
        try:
            job = await JobService(Session).retry(job_id, settings.job_max_attempts)
        except JobNotFound as exc:
            raise HTTPException(404, 'Job not found') from exc
        except JobConflict as exc:
            raise HTTPException(409, detail={'code': 'JOB_NOT_RETRYABLE', 'message': str(exc)}) from exc
        return {'id': job.id, 'status': job.status}
    @app.get('/v1/jobs/{job_id}/content', dependencies=[Depends(require_auth)])
    async def job_content(job_id: str):
        async with Session() as db:
            j=await db.get(Job,job_id)
            if not j or not j.output_asset_id:raise HTTPException(404,'Job output not found')
            a=await db.get(Asset,j.output_asset_id)
            if a is None:
                raise HTTPException(404, 'Job output asset not found')
            safe_root = (settings.storage_root / 'assets').resolve()
            output_path = Path(a.path).resolve()
            if safe_root not in output_path.parents or not output_path.is_file():
                raise HTTPException(404, 'Job output asset not found')
            return FileResponse(output_path,media_type=a.media_type,filename=a.filename)
    return app


app = create_app()
