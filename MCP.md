# 第 4 步的检索工具

企业资料从当前案卷读取。公开数据由供应商 MCP 返回。工具装配入口是 `trademark_monitor_agent.public_mcp.load_case_tools(records, clients)`，返回以注册名为键的工具字典。主图继续使用阶段 0 的 echo。

## 公有工具与接入

| clients 键 | 原生工具及用途 | 接入 |
| --- | --- | --- |
| `logomaker` | `search_trademarks` 查注册记录；`search_nice_items` 按类别或类似群查项目；`browse_nice_catalog` 浏览目录。历史版本和跨群注释需按实际返回核实。 | Streamable HTTP：`https://tm.logomaker.com.cn/mcp`，由兼容的 MCP 客户端完成浏览器 OAuth 授权。[工具清单](https://www.logomaker.com.cn/tm/mcp) · [接入说明](https://www.logomaker.com.cn/tm/mcp.md) |
| `iphouse` | `search_trademark_objections` 查异议决定，`search_trademark_review_cases` 查评审决定，`search_cases` 查法院裁判。配套详情工具按命中 ID 读取理由。法条用 `legal_article_search`，版本效力可用 `legal_search` 和 `legal_detail` 核对。 | Streamable HTTP：`https://mcp.iphouse.cn/mcp`，由运行环境提供企业 Bearer API Key。[工具清单](https://mcp.iphouse.cn/mcp/tools-catalog) · [接入说明](https://mcp.iphouse.cn/mcp/guide) |
| `veyip` | `search_regulations` 搜法规或指南，`list_regulations` 和 `get_regulation_section` 用于定位和读取原文。搜索参数为 `q`、`collection`、`limit`；判断历史适用日期需要另核版本。 | Streamable HTTP：`https://www.veyip.com/api/mcp`，免密钥。[工具清单及接入说明](https://www.veyip.com/ai) |

传入已授权、已打开的 MCP 客户端，保持连接至本轮工具调用结束。装配时读取账户可见的全部目录页，检查重名，仅启用代码中列出的只读工具。查询使用供应商原名和参数结构。通过调用结果中的 `isError` 区分上游工具错误和成功响应；鉴权、网络或目录读取异常会向调用方传播。

以下示例可在项目虚拟环境运行。它创建空的本地案卷，仅向惟专发送公开检索词。

```python
import asyncio
from mcp import Client

from trademark_monitor_agent.private_records import CaseRecords
from trademark_monitor_agent.public_mcp import load_case_tools


async def main():
    records = CaseRecords(company_id="demo", case_id="demo", version="1")
    async with Client("https://www.veyip.com/api/mcp", read_timeout_seconds=15) as client:
        tools = await load_case_tools(records, {"veyip": client})
        result = await tools["search_regulations"].ainvoke({"q": "商标异议", "limit": 1})
        print(result)


asyncio.run(main())
```

权大师也提供商标检索、尼斯分类和评审文书 MCP。其工具清单随企业订阅动态下发，取得 AppKey 后才能核实工具原名和完整参数。本项目当前选择上表列出的服务。[权大师官方适配器](https://github.com/qds2026/quandashi-trademark-mcp)

## 私有工具的数据入口

内网业务服务负责鉴权，并为一次分析导出同一企业、案号及版本下获准交给模型的材料。将导出的 JSON 传给 `CaseRecords.model_validate_json(...)`。快照包括 `company_id`、`case_id`、`version` 以及公告、权利台账、历史档案和分段原文四个集合。集合字段和必填项可用 `CaseRecords.model_json_schema()` 查看。只使用私有数据时传 `clients={}`。

私有工具的注册名前缀为 `enterprise_`。每个引用由 `source_id` 和 `locator` 共同定位。检索得到引用后，可调用 `enterprise_read_source_excerpt` 读取快照中的授权片段。模型的参数中没有公司、案号、文件路径或连接凭据。
