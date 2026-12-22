# Phase 1 status

## Current status summary (2026-12-23)

Phase 1.7 完成基础服务本地验收及 Linux 部署准备。Alembic head 为 `e56117ac409a`。原有 80 项与本轮新增 13 项测试全部通过，生产验证范围仍以本地 ASGI 和临时数据库为限。

Phase 1.4 的媒体验证、上传去重、衍生登记、单区间下载、离线资产清理和容量检查继续通过回归测试。Phase 1.5 验证了并发领取、旧执行记录写入隔离、取消、超时、并发重试、幂等创建、服务恢复以及可下载的 Mock PNG。

Implemented with explicit boundaries: cleanup only handles old UUID regular files under direct `temp/` and `assets/` directories and refuses apply when the cooperative storage lock is unavailable. A maintenance operator must stop all storage writers; processes that ignore this lock cannot be detected. `reclaimable_bytes` is an estimate, while `reclaimed_bytes` records successful unlink operations. Production startup compares actual database heads with Alembic heads and never migrates the schema itself.

当前部署范围为单服务实例和单执行器。默认 CPU Mock 保持可用，GPU 任务需要由执行器声明资源。Linux RTX 4090 的真实 NVML 数据、CUDA 显存竞争及外部模型退出确认仍待实机验证。心跳过期或所有者退出时保持租约阻塞，等待运维确认。媒体验证仍为结构探测或图片首帧验证，下载支持单区间。

The historical entries below are retained as records of earlier phase status; newer entries and this summary supersede earlier “not implemented” statements.

## Phase 1.7 基础服务最终验收和 Linux 部署准备

- 核对运行和开发依赖，将 Pillow 加入正式运行依赖，保留可选的 GPU 和开发安装组。复用现有 .venv，实际验收使用 macOS Python 3.13.18 和 SQLite 3.54.0，项目声明 Python 3.11+。当前目录无 Git 元数据。
- 增加 `app/ops/` 与 `restart.sh`、`migrate.sh`、`backup.sh`，更新安装、启动、停止、状态及诊断脚本。管理实例和操作均受锁保护，控制请求由持锁进程处理，旧 PID 不作为发信号依据。默认以前台及单 worker 启动，后台启动须等待本实例的 ready 响应。默认启动要求数据库已经迁移。
- 显式数据库升级先备份存在且需要升级的数据库。SQLite Online Backup API 能读取已提交 WAL 数据，快照经校验后独立可读。全新和历史库升级在临时 SQLite 测试，head 仍为 `e56117ac409a`，未新增迁移。
- 生产启动拒绝空密钥或样例密钥，拒绝不兼容数据库。API 暴露 Bearer OpenAPI 安全定义，与真实注册的执行器核对模型可用性，并明确预留推理功能。ffprobe 仅启用本地文件协议和本阶段支持的媒体容器。
- 新增完整 ASGI E2E，验证迁移、生命周期、认证、PNG 上传及 Mock 取消和重试、输出登记、SHA256、Range 与重启后持久化。另有真实 SQLite WAL 备份和旧 PID 安全、独立子进程管理协议测试。
- 最终本地验证为 pytest 收集 93 项、93 passed，Ruff All checks passed，mypy 37 个源码文件通过，compileall 退出码 0，八个 Bash 脚本语法检查通过。实跑 doctor、临时迁移和备份命令通过。沙箱拒绝绑定回环 TCP，后台启动预检按预期失败，实际监听、Linux RTX 4090 部署和 Tela 推理留待实机。
- 部署说明见 [Linux 部署](docs/deployment-linux.md)，各阶段验收边界见 [基础服务验收](docs/phase1-acceptance.md)。Phase 1 本地验收结束。

## Phase 1.6 GPU 资源调度与跨进程互斥

- 完善 `app/gpu/monitor.py`，将 NVML 采样移出事件循环，读取 UUID、名称、显存、利用率、温度、驱动及计算进程。监控缺失字段返回空值，无 NVIDIA 驱动仍可启动。
- 新增 `app/gpu/resources.py`、`lock.py`、`leases.py`、`manager.py`。获取流程先取得 UUID 对应的 `flock`，刷新监控，再以 SQLite 短事务校验 attempt 所有权并创建租约。部分唯一索引限制同一 UUID 或同一 attempt 只保留一个活动或阻塞租约。
- 新迁移 `e56117ac409a` 继承 `bac813fb4e12`。旧租约没有稳定设备或执行记录，升级后保存为待确认的阻塞记录。真实迁移验证使用临时 SQLite，保留原表关系并检查外键。
- 调度器支持 `waiting_gpu`、显存和外部计算进程检查、采样过期拒绝、带原因的等待超时及取消。GPU 执行器需明确确认任务停止，才能安全释放租约并允许再次分配。外部结果不确定时保留阻塞记录。状态和租约历史分别通过 `GET /v1/gpu/status` 和 `GET /v1/gpu/leases` 查询。
- 独立子进程测试验证同卡互斥、不同卡独立、正常退出和强制终止后的文件锁释放，以及文件锁可重新取得时仍保留遗留租约阻塞。模拟 GPU 测试覆盖显存限制、旧 token、旧 attempt、数据库失败补偿、超时、取消、输出发布和未知停止状态。macOS 实际运行 doctor，返回空设备及 `NVMLError_LibraryNotFound`。
- 真实回归输出为 pytest 收集 80 项、80 passed，Ruff All checks passed，mypy 33 个源码文件通过，compileall 退出码 0。运行和迁移测试使用临时数据库、锁目录和媒体目录。
- 运维配置、阻塞恢复和实机待验证项目见 [GPU 资源调度](docs/gpu-scheduler.md)。

## Phase 1.5 持久化任务调度

- 新增 `app/tasks/state.py`、`app/tasks/service.py`、`app/tasks/runner.py`，复用 JobRepository 及 AssetService。SQLite 条件更新领取任务，状态变更与事件同事务提交，当前 attempt 编号、ID 和 token 共同校验执行所有权。模拟竞争测试中八个并发数据库连接只有一个领取成功。
- 新增 Alembic 迁移 `bac813fb4e12`，继承 `6c89db76b265`，添加执行记录表和输入及输出关联表，并保留旧任务、资产引用和历史事件。迁移验证使用临时 SQLite。
- FastAPI 生命周期下运行一个调度器。支持取消、超时、显式重试、规范化请求幂等及启动恢复。原始输入、模型和参数快照在重试时保留。状态不明的外部任务拦截重试。
- 执行器使用隔离的尝试目录和输入副本。输出先做媒体验证，再在检查所有权后登记资产、可选衍生关系及完成记录。Mock 仅在开发和测试环境注册，实际产出 PNG 并通过资产接口和任务接口下载。
- API 增加分页、状态筛选和执行记录查询。配置示例增加调度参数，使用方式见 [持久化任务调度](docs/job-scheduler.md)。
- 新增 12 项调度测试和 1 项迁移测试，并保留原有 46 项。实际执行结果为 pytest 收集 59 项、59 passed，Ruff All checks passed，mypy 29 个源码文件通过，compileall 退出码 0。pytest 报告 53 条依赖弃用提示。

## Initial status record (historical)

At the initial project continuation, the FastAPI factory and routes, bearer authentication, request IDs, SQLite models, streaming upload and hash deduplication, protected originals, development-only Mock execution persisted to SQLite, basic NVML status and local scripts had been introduced.

At that point, Alembic migrations/repositories, scheduler claims and cross-process GPU locking, ffprobe metadata validation, cancellation of running execution, full configuration/security handling, tests and successful lint/type verification were still pending.

Initial environment inspection found Python 3.13.18, an existing local virtual environment and no Git metadata in the server directory.

## Phase 1.1 continuation (2026-12-22)

- Inspected project: this directory has no `.git` metadata, so `git status` / `git diff` are unavailable here. Python is 3.13.18; `.venv` exists.
- Updated pyproject dependencies to include Alembic and PyYAML typing stubs, corrected the optional `all` group, and configured pytest test discovery.
- Attempted `python -m pip install -e '.[dev]'`; blocked by DNS/network failure resolving pypi.org while building install requirements. No new packages were installed.
- Existing requirements for Alembic, ffprobe validation, atomic task claiming, full task state machine, tests and passing lint/type checks remain unmet. Phase 1 is not accepted.

## 基础工程修复与 Phase 1.2 API 测试（本轮）

### 实际新增
- `tests/conftest.py`：TestClient 生命周期 fixture；每项测试使用 `tmp_path` 下独立 SQLite 数据库和资产目录，GPU检测替换为空设备列表。
- `tests/test_health.py`：health、ready、Request ID。
- `tests/test_auth.py`：缺少/错误/正确 Bearer Key。
- `tests/test_config.py`：YAML加载及环境变量覆盖。
- `tests/test_application.py`：应用生命周期、无GPU启动、生产环境禁用 Mock 提交。

### 实际修改
- `app/main.py`：上传字段改用 `Annotated`；收窄执行器异常捕获；处理查询对象可能为空；整理模型响应。
- `app/gpu/monitor.py`：收窄 NVML 失败异常类型。
- `app/config/settings.py`：补齐类型注解与 Tela URL 设置。
- `mypy.ini`：显式包根路径，针对未安装 stub 的 yaml 和 pynvml 模块局部允许缺失导入类型。

### 验证记录
- `.venv/bin/python -m pytest --collect-only -q`：收集 9 项。
- `.venv/bin/python -m pytest -q`：9 passed。
- `.venv/bin/python -m ruff check .`：All checks passed。
- `.venv/bin/python -m mypy app`：Success，13 source files。
- `.venv/bin/python -m compileall app`：完成，退出码 0。

pytest 输出有第三方依赖弃用警告（pytest-asyncio fixture loop scope、Starlette/httpx TestClient 和 aiosqlite event loop）；不影响本轮测试结果。测试使用 SQLAlchemy `create_all` 临时初始化，仅用于当前 API 测试，不构成 Alembic 迁移验证。Alembic 尚未安装，正式迁移仍未实现。

## Phase 1.3 数据库迁移与 Repository

- 新增 Alembic 异步迁移环境与初始迁移 `c62693b09732`；覆盖 assets、asset_derivations、model_registry、jobs、job_events、gpu_leases。索引包含哈希、源资产、任务状态/优先级/创建时间、模型及事件任务ID。
- 将 `app/database.py` 调整为 `app/database/` 包（核心模型在 `core.py`），保留 `from app.database import ...` 公共导入；新增 AssetRepository、JobRepository、ModelRepository。Repository 不自行 commit，事务由调用方控制。
- SQLite连接启用外键和 5 秒 busy_timeout。生产 lifespan 不再调用 create_all；要求存在 Alembic 版本表，启动脚本先升级到 head。开发/test仍保留 create_all 辅助。
- 新增 `docs/database-migrations.md`，说明迁移命令及现存 create_all 数据库的备份、结构核对和仅人工基线登记策略。没有对真实用户数据库执行任何迁移或 stamp。
- 新增 `tests/test_migrations.py` 与 `tests/test_repositories.py`。迁移使用独立 tmp_path SQLite 并验证 head、完整表、重复升级保留行及 ORM表结构；Repository测试验证提交/读取、回滚和唯一约束。
- Alembic 1.20.1 已安装到现有 .venv。
- 实际验证：pytest 14 passed；Ruff All checks passed；mypy Success（18 source files）。
- 仍需注意：SQLite 外键连接钩子目前绑定应用全局 engine；测试 repository 引擎没有单独验证外键约束。生产版本检查当前确认存在版本表但未比对应用 head；脚本执行 upgrade head 提供版本同步。已有旧 create_all 数据库的自动结构差异报告尚未实现，需人工按文档核对。任务调度原子性仍留待 Phase 1.5。

## Phase 1.4 media work (partial, not accepted)

- Added `app/media/types.py` Pydantic `MediaMetadata` schema and `app/media/probe.py` async safe-argv ffprobe wrapper with timeout kill/reap, return-code and JSON validation, and rational/unknown numeric parsing.
- Installed Pillow 13 into the existing `.venv` for planned image validation; image decode/upload integration has not yet been implemented.
- Re-ran test suite after database refactor and probe additions: 14 passed. Ruff initially found two import-order issues in new media files; fixed and reran successfully. Mypy succeeded (20 source files); compileall succeeded.
- Phase 1.4 remains incomplete: media probe is not connected to upload, no real image/video/audio validation, no asset metadata schema migration, no Range response, no derivation service/routes, no cleanup service, and no media test suite. Database migration remains initial revision c62693b09732; no new schema migration was created this partial pass.

## Phase 1.4.1 媒体探测与内容验证

- 完善 `app/media/probe.py`：安全 argv 调用 ffprobe，处理缺失工具、超时清理、退出错误和异常 JSON；解析音频/视频流，排除 attached_pic，支持多音轨计数，保留帧率有理数表示，未知帧数为 None，不根据时长推算帧数。
- 新增 `app/media/image.py`：Pillow 实际识别并解码 JPEG/PNG/WebP，返回尺寸、模式、alpha、动画标志/帧数、MIME 和字节数；拒绝空/损坏/伪装文件及像素超限。
- 新增 `app/media/validator.py`：统一识别图片/音视频，计算 SHA256，检查文件存在、空文件/字节限制、声明类型冲突及媒体时长限制，返回 MediaMetadata 和分类错误码。
- 新增测试 `tests/test_media_probe.py`、`tests/test_image_validation.py`、`tests/test_media_validator.py`。实际通过 Pillow 生成图像、FFmpeg 生成 MP4/WAV。
- 最终验证：收集 22 项；pytest 22 passed；Ruff All checks passed；mypy Success（22 source files）；compileall 成功。输出包含 FastAPI/httpx、pytest-asyncio/aiosqlite 第三方弃用警告。
- Phase 1.4.1 的独立媒体验证可用，但未接入上传 API（按本轮禁止事项）。测试覆盖包含视频及音频实际素材，但尚未覆盖所有列出的异常组合（多音轨、attached_pic、异常 JSON 注入等）。动画图片目前报告帧数/动画标志，Pillow验证并解码首帧，未逐帧验证动画全帧；不能将其宣称为全帧有效。

## Phase 1.4.2 upload integration (current)

- Added migration `4ae540199e22` (down revision `c62693b09732`) with backward-compatible `validation_status` defaulting to `unverified` and nullable `validation_level`; initial migration was not edited.
- Connected `validate_media` to `POST /v1/assets`: stream to exclusive temp file, calculate SHA256 during write, validate before dedup/final move, persist MediaMetadata JSON and valid/structural state, compensate for DB commit failure.
- Added `tests/test_asset_upload.py` for real PNG metadata/hash/dedup/download, MP4, and WAV uploads.
- Validation: 24 tests passed; Ruff passed; mypy passed (22 source files); compileall passed. Migration tests use temporary SQLite.
- Remaining: concurrent same-hash upload race is not tested/handled cleanly; YAML media parsing/validation is partial; error mapping is minimal; no dedicated metadata endpoint. No user DB was touched.

## Phase 1.4.2补充修复（当前状态）

- SHA256现有索引升级为唯一索引，新增迁移 `efe4847d906c`（down_revision `4ae540199e22`）。上传文件最终路径仍为每请求UUID独占；IntegrityError时先rollback，只删除本请求UUID目标，再查询赢家记录且检查赢家文件存在，避免误删赢家文件。普通重复查询也检查物理文件存在。没有全局锁；数据库唯一约束负责跨进程仲裁。
- 媒体 YAML 配置已解析，Pydantic对字节数/像素/时长/超时作正数校验；DF_*变量覆盖YAML。配置值已传给流式上传限制及验证器的ffprobe调用。
- 增加并发ASGI上传测试、媒体配置验证测试。当前总计27项测试；Ruff、mypy、compileall均通过。并发测试使用8个线程请求同一张临时PNG，验证相同ID、单记录、内容正确及临时目录清空。
- 失败补偿：写入失败/验证失败清理临时文件；事务错误rollback并清除本请求独占目标；唯一冲突rollback、删本请求目标并查找已提交赢家。进程异常退出仍可能留下孤立UUID文件，留待后续受控清理机制；跨进程安全由SQLite唯一约束提供，非进程内锁保证。
- 实际HTTP异常返回包括 FILE_TOO_LARGE 413、UNSUPPORTED_MEDIA_TYPE 415、媒体错误422、工具缺失503、探测超时504、存储/登记失败500。当前 MEDIA_PROBE_FAILED按用户媒体无效处理为422。

## Phase 1.4.3 Range downloads and derivation links

- Added single-range streaming support to authenticated asset content endpoint: closed, open-ended, and suffix byte ranges return 206 with correct range/length; unsatisfiable and unsupported multi-range return 416. Full response remains FileResponse 200. Asset path is resolved and required to remain under controlled assets root. Multi-range intentionally unsupported.
- Added derivation `job_id` and nullable JSON `parameters` plus FK in Alembic migration `6c89db76b265` (head `6c89db76b265`, parent `efe4847d906c`); previous migration files unchanged.
- Added `AssetService.link_derivation` with source/output existence checks, no self links, duplicate rejection, cycle detection and metadata capture; authenticated `derivations` and `sources` query endpoints. Delete refuses any derivation reference or active job reference.
- Added Range and derivation service tests; total collected/executed 29 tests. pytest: 29 passed. Ruff passes; mypy passes (23 source files); compileall passes. Migration tests execute the new head on temporary SQLite.
- Remaining: the service registers links for already registered assets; it does not yet publish/validate server output files as a single integrated `register_derived_asset` workflow. Content response uses a synchronous file read inside async generator (bounded 1 MiB chunks) and should be moved to thread-backed reads for high concurrency. No multi-range support. Deletion remains conservative and protected original assets cannot be deleted.

## Phase 1.4.3补充修复

- 提取 `AssetService.publish_file`，POST上传与推理输出登记共用媒体验证、哈希去重、不可覆盖硬链接发布、flush和事务补偿。
- 新增 `register_derived_asset`：仅接收 `storage_root/jobs` 中服务端常规文件；复制至受控临时区、验证并哈希；在同一个AsyncSession事务内确认source/job、登记输出资产及关系。输出与source哈希一致返回 unchanged；与其他既有资产一致复用并建立关系。关系失败时回滚并仅清理本调用独占路径。
- 关系建立前执行SQLite写意图，串行化图检查和写入；反向并发测试保证最多一个边成功。仍受SQLite忙锁/单机事务约束，不是集群锁。
- Range改为同步分块迭代器，由Starlette线程池迭代，保持单Range响应及句柄上下文关闭。
- 新增衍生输出登记测试并扩展关系并发测试；测试总数32。pytest全部通过；Ruff、mypy（23个源码文件）、compileall通过。没有新增迁移。
- 未覆盖服务硬崩溃后的孤立文件清理；无共享Blob引用计数/GC；多Range仍不支持。

## Phase 1.4.4 安全文件清理与媒体资产最终验收

### 实际实现

- 新增 `app/storage/cleanup.py` 独立维护命令，默认预览；仅扫描存储根下直接的 `temp/` 和 `assets/` 常规文件，按 UUID 命名规则、保留时间及数据库路径引用判断候选。不会扫描 `jobs/`，拒绝符号链接、未知文件、目录逃逸及数据库/版本检查失败。删除前重查数据库引用，并比较文件设备号与 inode。
- 新增 `app/storage/maintenance.py` 基于 `flock` 的协作式存储锁。API生命周期持有锁；`--apply` 需要独占锁，服务运行时会拒绝。Dry-run只读，报告包含候选、保护、跳过、估算可回收字节、实际删除字节和错误。
- 新增 `GET /v1/storage/status`，对配置的 `storage_root` 文件系统返回容量数据。`min_free_bytes` 可配置；上传前空间低于阈值时返回 HTTP 507 `STORAGE_CAPACITY_EXCEEDED`，不会自动删除资产。
- 新增 `app/database/revisions.py`：生产启动比较实际数据库 revision 集合与 Alembic 动态 head 集合，拒绝缺失、落后、未知版本；应用启动只检查、不迁移。启动失败时释放存储锁。
- SQLite 继续统一使用 `configure_sqlite_engine()` 的外键和 busy_timeout 配置；Repository及独立测试Engine都通过该入口配置。真实外键测试覆盖 source、derived 和 job 外键失败、回滚及合法关系提交。
- 扩展媒体探测边界测试，使用FFmpeg生成多音轨MP4、音频M4A、带封面图片的MP3，并测试异常JSON、缺失字段、工具缺失、超时及分数帧率。
- 更新 `scripts/doctor.sh`、`configs/config.example.yaml`、`docs/media-assets.md`、`docs/database-migrations.md`。无新增迁移，head仍为 `6c89db76b265`。

### 新增测试与实际验证

- Phase 1.4.4相对其32项基线新增14项测试；当前共收集46项。
- `.venv/bin/python -m pytest --collect-only -q`：46 tests collected。
- `.venv/bin/python -m pytest -q`：46 passed，0 failed。包含测试内通过临时SQLite实际执行Alembic迁移，并对子进程执行清理命令 `--dry-run` 与 `--apply`；所有数据库和媒体文件均位于 `tmp_path`。
- `.venv/bin/python -m ruff check .`：All checks passed。
- `.venv/bin/python -m mypy app`：Success，26 source files。
- `.venv/bin/python -m compileall app`：退出码0。
- `scripts/doctor.sh`：成功退出；检测到macOS无NVML GPU，打印实际存储文件系统容量、FFmpeg/ffprobe路径及Alembic head `6c89db76b265`。
- pytest仍报告第三方弃用提示（Starlette/httpx TestClient、pytest-asyncio fixture loop scope、Alembic path separator、aiosqlite event-loop提示）；不影响结果。

### 仍有的边界

- `flock`是同机协作锁，不能阻止不使用该锁的外部工具；因此 `--apply` 文档要求独占维护窗口。
- 文件系统发布和SQLite事务没有跨资源原子性；进程崩溃仍可能产生孤立受控文件，后续由人工预览并执行本命令清理。
- 清理仅处理受控 UUID临时文件及资产目录孤立文件，保留 `jobs/` 工作文件；没有自动定时器，也没有共享Blob引用计数或分布式清理。
- 媒体结构探测不代表完整视频解码；动画图片仍只解码首帧；多区间Range仍返回416。
- 本轮没有访问或迁移用户真实数据库、资产目录，也没有引入Phase 1.5任务调度或Tela推理。
