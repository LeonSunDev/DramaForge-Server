# Phase 1.5 持久化任务调度

在迁移后的 SQLite 数据库中，`jobs` 保存任务、原始输入及模型和参数快照，`job_attempts` 保存每次执行的编号、所有权、心跳、结果及失败原因。`job_events` 与状态更新在同一事务中提交，输入和输出通过关联表及外键保护。旧任务的参数、输入、输出及事件由迁移保留。

## 状态与所有权

| 当前状态 | 可转换到 |
| --- | --- |
| `queued` | `preparing`、`canceled` |
| `preparing` | `waiting_gpu`、`running`、`failed`、`canceling`、`interrupted` |
| `waiting_gpu` | `running`、`failed`、`canceling`、`interrupted` |
| `running` | `postprocessing`、`failed`、`canceling`、`interrupted` |
| `postprocessing` | `completed`、`failed`、`canceling`、`interrupted` |
| `canceling` | `canceled`、`interrupted` |
| `failed`、`canceled`、`interrupted` | 满足重试条件时回到 `queued` |
| `completed` | 终态 |

领取操作用一条带 `RETURNING` 的 SQLite 条件更新，按优先级降序、创建时间升序、任务 ID 升序选取候选。同一事务递增执行编号、创建 attempt 并记录事件。需要 SQLite 3.35 或更新版本。后续写入校验任务 ID、当前 attempt 编号和 ID、claim token 及状态。旧执行者即使持有当时的有效 token，也无法写入新一轮执行。claim token 仅保存在数据库中。

FastAPI 生命周期持有存储协作锁并运行一个调度循环，每次执行一个任务。调度器只领取本进程已注册引擎的任务。开发和测试注册 MockEngine，它执行可中断的测试步骤并生成 PNG，跳过 `waiting_gpu`。进度取自执行器回调，尚无报告时为 `null`。

## 取消、重试与恢复

排队任务可以直接取消。执行中的取消先提交 `canceling`，再通知执行器。执行结束、释放资源并清理工作目录后确认 `canceled`。完成与取消竞争同一状态，获胜事务决定最终结果。引擎无法取消时 API 返回 `CANCELLATION_UNSUPPORTED`。

重试保留原始请求及历史记录，下一次领取消耗一个新 attempt 和 claim token。默认最多三次执行，包含第一次。重复提交同一幂等键和规范化请求返回同一个任务，内容变化返回 409。

启动会校验 Alembic head，恢复时保留排队与完成记录，将失去执行者的活动任务记为 `interrupted`。确认旧的本地 Mock 执行已结束后可手动重试。外部引擎停止未确认时禁止重试。关闭时先停止领取并通知活动执行器，在配置的时间内等待退出。心跳用于记录活动情况，当前版本没有按心跳超时自动重新领取任务。

## 产物登记

每次执行使用 `storage_root/jobs/{job_id}/{attempt_id}/`，执行器读取输入副本。输出媒体在写事务外验证，通过所有权校验后复用 AssetService 发布与 SHA256 去重。资产登记、可选衍生关系、输出关联、attempt 完成及任务完成在同一个数据库事务内提交。文件系统与 SQLite 的提交间隔仍可能因进程崩溃留下孤立文件，受控资产文件可用 Phase 1.4.4 的离线命令清理。

## API

接口使用 `Authorization: Bearer <DF_API_KEY>`。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/dev/mock-jobs` | 开发和测试环境提交 Mock 任务，可带 `Idempotency-Key` |
| GET | `/v1/jobs` | 列表，支持 `status`、`offset`、`limit` |
| GET | `/v1/jobs/{job_id}` | 检查状态、输入、参数、输出、时间和错误 |
| GET | `/v1/jobs/{job_id}/logs` | 查询任务事件 |
| GET | `/v1/jobs/{job_id}/attempts` | 查询执行历史及输出元数据 |
| POST | `/v1/jobs/{job_id}/cancel` | 取消请求 |
| POST | `/v1/jobs/{job_id}/retry` | 手动重试 |
| GET | `/v1/jobs/{job_id}/content` | 下载首个输出，其他输出使用资产下载接口 |

```bash
curl -X POST http://127.0.0.1:8766/v1/dev/mock-jobs \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: local-smoke-01' \
  -d '{"priority":1,"parameters":{"mock_steps":3,"mock_color":"#123456"}}'
```

配置位于 `scheduler`，支持 `max_attempts`、`execution_timeout_seconds`、`poll_interval_seconds`、`shutdown_timeout_seconds`，对应环境变量见 `.env.example`。Phase 1.6 为声明 GPU 需求的执行器加入独占租约和 `waiting_gpu` 等待期限。GPU 引擎取得租约后才准备 GPU 输入，确认工作结束后才释放租约和提交产物。默认开发入口仍运行 CPU Mock。设备选择、阻塞与恢复流程见 [GPU 资源调度](gpu-scheduler.md)。
