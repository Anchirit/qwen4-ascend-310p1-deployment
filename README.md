# Qwen4 on Ascend 310P1

面向单颗 Ascend 310P1 的 Qwen4-35B-A3B W8A8 部署。TP1、FP16 KV、ACLGraph，提供 MTP 生成档和长对话前缀复用档。

| 档位 | 最大上下文 | 工作方式 | 单路生成实测 |
| --- | ---: | --- | ---: |
| a64 | 65,536 | MTP K=1 | 25.15 tok/s |
| a128 | 131,072 | MTP K=1 | 24.26 tok/s |
| b64 | 65,536 | 进程内前缀缓存 | 16.90 tok/s |
| b256 | 262,144 | 进程内前缀缓存 | 14.89 tok/s |
| b512 | 524,288 | 进程内前缀缓存 | 13.49 tok/s |

以上为同一 96 GB 310P1、约 8K 输入的历史单路测试。A 档关闭思考，B 档使用低推理档位和热续写。B 256K 在约 40K 热续写中实测 15.22 tok/s。32K 前缀命中时热首包约 1.5 秒。表中窗口是服务容量，速度对应上述实测负载。

## 部署

需要 Linux x86-64、Docker、Bash、Git、Python 3.9+、curl、util-linux 和已能运行 npu-smi 的 Ascend 驱动。验证环境使用 96 GB 的 310P1，驱动版本 24.1.t29。脚本通过 runc 直通 `/dev/davinci0`，宿主需要存在 `/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 和相应驱动目录。默认给容器 22 GiB 宿主内存，可用 `QWEN4_HOST_MEMORY_GIB` 调整。权重约 84.4 GB，另需为镜像和编译产物留空间。构建不占 NPU。

从仓库根目录运行：

```bash
MODEL_DIR="$PWD/models/Qwen4-35B-A3B-w8a8"
python3 download-model.py "$MODEL_DIR"
docker pull "$(bash deploy.sh image)"
bash deploy.sh prepare "$MODEL_DIR"
bash deploy.sh start b256 "$MODEL_DIR"
bash deploy.sh status
```

模型来自 [ModelScope](https://www.modelscope.cn/models/neusemi/Qwen4-35B-A3B-w8a8)，下载支持续传，并按本仓库的 SHA-256 清单校验。镜像使用 [固定版本和摘要](runtime/versions.toml)。如已加载同一摘要的镜像，可以跳过拉取。准备阶段会取得固定的 vLLM-Ascend 上游源码并编译扩展。已有该提交对应的源码目录时，可在 `prepare` 前设置 `VLLM_ASCEND_SRC`。镜像和源码均已就绪时，可用 `QWEN4_OFFLINE=1` 离线准备。容器启动时会按原路径只读挂载权重。

服务默认监听 `127.0.0.1:8000`。首次启动需等权重加载和 ACLGraph 捕获完成，然后运行：

```bash
bash deploy.sh smoke
```

预期 `OK: qwen4 answered 42 via /v1/responses`。API 根地址为 `http://127.0.0.1:8000/v1`，模型 ID 为 `qwen4`，推理档位可用 `low`。绑定其他地址时，在部署机设置 `QWEN4_BIND_IP`、可选的 `QWEN4_PORT` 和自行生成的 `VLLM_API_KEY`，再启动服务。客户端通过 Bearer 请求头提交同一密钥。

切档先执行 `bash deploy.sh stop`，再执行 `bash deploy.sh start a64 "$MODEL_DIR"` 等。可用 `bash deploy.sh check b512 "$MODEL_DIR"` 在不启动设备的情况下检查配置与挂载。B 档只复用当前服务进程内的前缀缓存，重启后需重新建立。

上游出处、第三方通知及适用许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [LICENSE](LICENSES/Apache-2.0.txt)。模型权重、镜像、驱动和编译产物由使用者分别获取或生成。

The original repository MIT notice is preserved in [LICENSE](LICENSE). See the third-party notices for the licenses applicable to the deployment and overlay sources.
