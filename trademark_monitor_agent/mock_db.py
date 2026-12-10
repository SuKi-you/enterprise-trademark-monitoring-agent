"""离线测试数据。名称、编号、权利期限和文件摘录均为虚构。"""

DAILY_ANNOUNCEMENTS = [
    {"name": "栖川智行", "nice_class": 39, "application_number": "99001391"},
    {"name": "栖川云图", "nice_class": 9, "application_number": "99001392"},
    {"name": "砚桥茶舍", "nice_class": 30, "application_number": "99001393"},
]

EXTERNAL_HISTORY = [
    {"name": "栖川智途", "nice_class": 39, "status": "已注册"},
    {"name": "栖川云册", "nice_class": 9, "status": "已注销"},
    {"name": "砚桥春茶", "nice_class": 30, "status": "已注册"},
]

INTERNAL_RIGHTS = [
    {"name": "栖川", "nice_class": 39, "valid_from": "2020-04-21", "valid_until": "2030-04-20"},
    {"name": "栖川云", "nice_class": 9, "valid_from": "2022-08-14", "valid_until": "2032-08-13"},
    {"name": "砚桥", "nice_class": 30, "valid_from": "2015-11-07", "valid_until": "2025-11-06"},
    {"name": "云图", "nice_class": 30, "valid_from": "2021-03-12", "valid_until": "2031-03-11"},
    {"name": "星耀", "nice_class": 9, "valid_from": "2020-08-19", "valid_until": "2030-08-18"},
]

INTERNAL_EVIDENCE = [
    {
        "file_id": "MOCK-EV-001",
        "keywords": ["栖川", "线下门店", "车辆共享"],
        "excerpt": "《栖川服务手册》第 3 页写明，用户可在栖川线下门店取还共享车辆。",
    },
    {
        "file_id": "MOCK-EV-002",
        "keywords": ["栖川云", "软件", "许可合同"],
        "excerpt": "《软件许可合同》附件一列明，栖川云桌面软件的授权范围包含路线规划模块。",
    },
    {
        "file_id": "MOCK-EV-003",
        "keywords": ["砚桥", "茶叶", "包装"],
        "excerpt": "《砚桥春茶包装打样单》第 2 页记录了茶罐正面的标识、印制数量和交样日期。",
    },
]
