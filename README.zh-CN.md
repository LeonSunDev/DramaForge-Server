# DramaForge-Server

DramaForge-Server 提供 API Key 保护的资产接口、SQLite 任务调度及开发环境 Mock 任务。Phase 2.2 通过 Tela CLI 接入 H3 Image 文生图、单参考图和多参考图任务。示例模型默认关闭，Linux GPU 实机验收待完成。详见 [H3 Image 配置与 API](docs/h3-image.md) 和 [Tela CLI 执行机制](docs/tela-cli.md)。

Phase 2.3 增加 FL2VA 与 Ref2VA 视频任务，支持文生视频、首尾帧及有序参考图。Linux 实机验证与模型开放流程见 [H3 Video](docs/h3-video.md)。

## 本地运行

```bash
cp .env.example .env
# 修改 DF_API_KEY
./scripts/install.sh
./scripts/migrate.sh upgrade
./scripts/start.sh
```

Swagger: http://127.0.0.1:8766/docs。业务接口使用 `Authorization: Bearer <DF_API_KEY>`。开发 Mock 闭环：`POST /v1/dev/mock-jobs`，JSON `{"parameters":{"example":true}}`，随后查询 `/v1/jobs/{id}` 并从 `/content` 下载结果。

SQLite 文件默认位于 `data/database/dramaforge.db`，上传文件写入 `data/assets`。缺少 NVML 或显卡时 GPU 状态为 `unavailable`。启动脚本校验 Alembic head，开发环境的 Mock 结果可下载为 PNG。详见 [Linux 部署](docs/deployment-linux.md)、[持久化任务调度](docs/job-scheduler.md) 和 [Phase 1 验收](docs/phase1-acceptance.md)。
