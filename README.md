# Hybrid RAG QA · 技术文档问答

面向 API 文档的中文问答系统。用 Chroma 和 BM25 检索英文资料，将候选交给 BGE 重排，再由 Qwen 根据原文回答。FastAPI 返回答案、引用编号、来源文件和文档版本。资料不足时支持拒答。

## 从两道错题看检索改进

- **跨段证据遗漏**。同一问题询问 yes 和 off 两个参数值。原排序把两段证据放在第 1、3 位，Top-2 只覆盖一半。对比 K 为 1、2、3、5 的结果后，选取 3 段作为生成上下文。
- **默认值示例错排**。省略参数时的默认值说明排在一般示例后。对明确询问省略行为的问题，在 BGE 重排后优先匹配英文原文中对应参数的 “is omitted” 表述。该规则依赖文档措辞。

## 实验结果

[题集](eval/questions.jsonl)包含一篇 FastAPI 文档的 6 个片段和 12 道人工标注问题。完整覆盖要求找全该题所有标注块。MRR 按首个命中计算。

| 检索配置 | 完整覆盖 | MRR |
|---|---:|---:|
| Dense Top-3 | 10/12 | 0.6667 |
| Dense + BGE Top-3 | 12/12 | 0.9167 |
| Dense + BM25 + RRF Top-3 | 12/12 | 0.7778 |
| 混合检索 + BGE Top-2 | 11/12 | 0.9167 |
| 混合检索 + BGE Top-3 | 12/12 | 0.9167 |
| 混合检索 + BGE + 省略条件匹配 Top-3 | 12/12 | 0.9583 |

[Ragas 逐题分数](eval/scores.json)共 36 项。Faithfulness 为 0.9792，Context Precision 为 0.9861，Context Recall 为 1.0000。Q006 仍有一个无关片段排在两段证据之间，Q009 的忠实度为 0.75。题集参与过调参，生成和评审使用相同模型，结果仅代表这组样本。

## 离线复核

使用 Python 3.10。只回放[历史排名](eval/ranks.json)时无需模型、密钥或向量库。

~~~bash
python -m pip install langchain-text-splitters==1.1.3
python eval/compare_service.py
~~~

安装服务依赖后可以运行 7 项离线测试，覆盖鉴权、输入校验、繁忙保护、降级、超时、账户异常、引用和排序。

~~~bash
python -m pip install -r requirements-service.txt
python -m unittest -v test_service
~~~

## 启动问答服务

准备本地 [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) 权重目录，以及兼容 OpenAI 的嵌入和聊天服务。通过环境变量注入 OPENAI_API_KEY、OPENAI_BASE_URL、RAG_WEIGHTS 和独立的高熵 RAG_TOKEN。可用 EMBEDDING_MODEL_NAME 和 CHAT_MODEL_NAME 覆盖默认模型。以下步骤会向模型服务提交数据并可能产生费用。

~~~powershell
python eval/build_snapshot.py
$env:RAG_DB = (Resolve-Path ./eval/chroma_snapshot).Path
$env:RAG_VERSION = 'fastapi-md-test'
python -m uvicorn service_api:app --host 127.0.0.1 --port 8000
~~~

另开一个已加载同一 RAG_TOKEN 的终端。接口文档在 /docs，健康检查在 /health/live 和 /health/ready。

~~~powershell
$h = @{Authorization = "Bearer $env:RAG_TOKEN"}
$q = @{question='省略 short 时默认值是什么？'} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/ask -Headers $h -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($q))
python eval/accept_service.py http://127.0.0.1:8000
~~~

回答状态为 answered 或 insufficient。通过 sources 中的 id 对应答案引用，通过 X-Request-ID 关联耗时和错误日志。编号校验不能保证每项结论均有原文支持。

## 重新采集和评分

停止服务后执行以下命令。前两条分别生成 Dense 和混合检索候选，第三条优先回放本地结果。最后一条用服务流程生成独立样本并打印目录。

~~~powershell
python eval/eval_collect.py --model $env:RAG_WEIGHTS
python eval/eval_collect.py --model $env:RAG_WEIGHTS --hybrid
python eval/compare_service.py
python eval/service_collect.py $env:RAG_WEIGHTS
~~~

在独立的 Ragas 0.4.4 环境中运行 python eval/eval_ragas_v34.py --samples 样本目录/samples.jsonl。加 --check-only 可离线校验，加 --resume 完整报告路径可复用同源成功项。模型和服务版本变化可能影响结果。

## 使用边界

服务按单个知识版本预建 BM25 索引，单进程同时处理一个问答请求。更新文档后应重建快照并重启。对外部署前应补充 TLS、限流、授权隔离、独立业务题集与容量测试。原 Streamlit 演示入口 app_file_uploader.py 和 app_qa.py 需另装 streamlit，仅供本机使用，默认检索配置与服务不同。

示例文档改编自 [FastAPI Query Parameters](https://github.com/fastapi/fastapi/blob/master/docs/en/docs/tutorial/query-params.md)，包含本地补充内容。原文及题集中的引用遵循 [FastAPI MIT 许可](FASTAPI-LICENSE.txt)。
