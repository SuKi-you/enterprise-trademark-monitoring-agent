"""发现供应商原生只读工具，与本案私有工具一起交给第 4 步调用方。"""

from collections.abc import Mapping

from jsonschema.validators import validator_for
from langchain_core.tools import BaseTool, StructuredTool
from mcp import Client, types

from .private_records import CaseRecords
from .tools import create_private_tools


# 同一供应商可能还有充值、提交咨询或释放快照等工具。这里只启用本案所需的查询。
READ_TOOLS = {
    "logomaker": {"search_trademarks", "search_nice_items", "browse_nice_catalog"},
    "iphouse": {
        "search_trademark_objections", "get_trademark_objection_detail",
        "search_trademark_review_cases", "get_trademark_review_case_detail",
        "search_cases", "get_case_detail", "legal_article_search", "legal_article_detail", "legal_search", "legal_detail",
    },
    "veyip": {"search_regulations", "get_regulation_section", "list_regulations"},
}


def _remote_tool(client: Client, definition: types.Tool) -> BaseTool:
    """保留原名、描述和参数约束；只将本次通过校验的参数发送给该服务。"""
    schema = dict(definition.input_schema)
    if not definition.description or schema.get("type") != "object":
        raise ValueError(f"MCP 工具缺少描述或对象参数结构：{definition.name}")
    if "properties" in schema and "patternProperties" not in schema:
        schema.setdefault("additionalProperties", False)
    validator_class = validator_for(schema)
    validator_class.check_schema(schema)
    validator = validator_class(schema, format_checker=validator_class.FORMAT_CHECKER)

    async def invoke(**arguments):
        validator.validate(arguments)
        result = await client.call_tool(definition.name, arguments)
        return result.model_dump(mode="json", by_alias=True, exclude_none=True)

    return StructuredTool.from_function(
        name=definition.name,
        description=definition.description,
        args_schema=schema,
        coroutine=invoke,
    )


async def load_case_tools(records: CaseRecords, clients: Mapping[str, Client]) -> dict[str, BaseTool]:
    """在已建立的 MCP 会话内装配工具。调用方维持会话直到本轮分析结束。

    clients 只传已启用的供应商；空映射可单独运行私有工具。读取所有目录页后检查原名冲突。
    返回值仅含本账户实际可见的白名单工具和五个企业工具，可直接按名称 ainvoke。
    """
    public: dict[str, BaseTool] = {}
    discovered: set[str] = set()
    for provider, client in clients.items():
        allowed = READ_TOOLS[provider]
        cursor = None
        seen_cursors: set[str] = set()
        while True:
            page = await client.list_tools(cursor=cursor, cache_mode="bypass")
            for definition in page.tools:
                name = definition.name
                discovered.add(name)
                if name in allowed:
                    if name in public:
                        raise ValueError(f"MCP 工具重复注册：{name}")
                    public[name] = _remote_tool(client, definition)
            cursor = page.next_cursor
            if not cursor:
                break
            if cursor in seen_cursors:
                raise ValueError(f"{provider} 的 MCP 目录分页游标重复")
            seen_cursors.add(cursor)
    private = create_private_tools(records, mcp_tool_names=discovered)
    return {**public, **{tool.name: tool for tool in private}}
