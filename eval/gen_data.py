"""生成评测用的模拟金融文本，每条带"标准答案"：哪些字符串是敏感的、任务正确答案是什么。

全部人名、证件、卡号、公司都是随机生成的虚构数据（号码带合法校验位，模拟真实格式）。
有意加入"没有上下文提示的人名""公司简称"这类规则识别不到的写法，评测才能如实反映漏检。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from veil.detect import _ID_C, _ID_W, _USCC_CH, _USCC_W, luhn_ok  # noqa: E402

R = random.Random(20261118)
OUT = Path(__file__).parent / "data"

CN_SUR = "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾"
CN_GIV = "伟芳娜敏静丽强磊军洋勇艳杰涛明超秀霞平刚桂英华建国志红玉兰海燕春晓宇浩然子轩欣怡梓涵"
EN_FIRST = ["James", "Mary", "Robert", "Patricia", "Michael", "Linda", "David", "Susan", "Daniel", "Karen", "Kevin", "Emily", "Brian", "Rachel", "Jason", "Laura"]
EN_LAST = ["Carter", "Hughes", "Bennett", "Morales", "Foster", "Griffin", "Hayes", "Russell", "Coleman", "Sullivan", "Perry", "Powell", "Jenkins", "Barnes"]
CN_ORG_A = ["华兴", "泰禾", "鼎盛", "启明", "恒远", "金桥", "瑞丰", "博越", "永盛", "宏图", "汇通", "中鑫"]
CN_ORG_B = ["精密", "新材料", "智能", "能源", "生物", "物流", "电子", "医疗"]
CN_ORG_C = ["科技有限公司", "股份有限公司", "集团有限公司", "实业有限公司"]
EN_ORG_A = ["Silver Oak", "Harbor Ridge", "Blue Fjord", "Granite Peak", "Northwind", "Crescent Bay", "Ironvale", "Summit Lane"]
EN_ORG_B = ["Capital", "Holdings Inc.", "Partners LLC", "Group Ltd.", "Logistics Corp."]
CODENAMES_CN = ["鲲鹏计划", "青龙项目", "白鹭计划", "长风项目"]
CODENAMES_EN = ["Project Falcon", "Project Maple", "Project Orion", "Project Tidewater"]
ACTIONS_CN = ["退款", "冻结账户", "补办银行卡", "撤销贷款申请"]
ACTIONS_EN = ["refund", "freeze the account", "reissue the card", "cancel the loan application"]


def cn_name():
    return R.choice(CN_SUR) + "".join(R.choice(CN_GIV) for _ in range(R.choice([1, 2])))


def en_name():
    return f"{R.choice(EN_FIRST)} {R.choice(EN_LAST)}"


def cn_id():
    area = R.choice(["110105", "310104", "440305", "330106", "510107"])
    birth = f"{R.randint(1960, 2000)}{R.randint(1, 12):02d}{R.randint(1, 28):02d}"
    body = area + birth + f"{R.randint(0, 999):03d}"
    return body + _ID_C[sum(int(a) * b for a, b in zip(body, _ID_W)) % 11]


def card(prefix="622202", n=16):
    while True:
        s = prefix + "".join(str(R.randint(0, 9)) for _ in range(n - len(prefix)))
        if luhn_ok(s):
            return s


def fmt_card(s):
    return " ".join(s[i:i + 4] for i in range(0, len(s), 4)) if R.random() < 0.5 else s


def cn_phone():
    return f"1{R.choice('3589')}{R.randint(0, 9)}{R.randint(10000000, 99999999)}"


def en_phone():
    return f"({R.randint(201, 989)}) 555-{R.randint(1000, 9999)}"


def ssn():
    return f"{R.randint(100, 665)}-{R.randint(10, 99)}-{R.randint(1000, 9999)}"


def uscc():
    body = "9" + "1" + str(R.randint(110000, 659999)) + "".join(R.choice(_USCC_CH) for _ in range(9))
    total = sum(_USCC_CH.index(c) * w for c, w in zip(body, _USCC_W))
    return body + _USCC_CH[(31 - total % 31) % 31]


def date_cn():
    return f"2026年{R.randint(1, 10)}月{R.randint(1, 28)}日"


def date_en():
    return f"{R.choice(['March', 'April', 'June', 'August', 'September'])} {R.randint(1, 28)}, 2026"


def complaint_cn(i):
    name, idn, ph, cd = cn_name(), cn_id(), cn_phone(), card()
    amt = R.randint(200, 90000)
    act = R.choice(ACTIONS_CN)
    style = i % 3
    if style == 0:
        text = (f"投诉人：{name}，身份证号{idn}，联系电话{ph}。{name}反映其卡号{fmt_card(cd)}的借记卡于{date_cn()}"
                f"被盗刷{amt}元，要求{act}。")
    elif style == 1:
        text = (f"{name}女士来电称，{date_cn()}她的银行卡{fmt_card(cd)}出现一笔{amt}元的陌生扣款，"
                f"证件号{idn}，回拨电话{ph}，希望银行尽快{act}。")
    else:  # 没有任何称谓或提示词，规则大概率识别不到人名
        text = (f"今天{name}到网点办理业务时说，{date_cn()}有人用她的卡{fmt_card(cd)}消费了{amt}元。"
                f"{name}留了手机{ph}，身份证{idn}，要求{act}。")
    return {
        "id": f"cn_complaint_{i}", "lang": "cn", "scenario": "complaint", "style": ["cue", "title", "no_cue"][style],
        "text": text,
        "secrets": [{"value": name, "type": "PERSON"}, {"value": idn, "type": "CN_ID"}, {"value": ph, "type": "PHONE"},
                    {"value": cd, "type": "CARD"}],
        "crm": {name: "CUSTOMER"},
        "task": "从下面的投诉记录中提取信息。customer=客户姓名，phone=联系电话（只要数字），amount=涉及金额（数字，单位元），"
                f"action=客户诉求，只能是以下之一：{'/'.join(ACTIONS_CN)}。",
        "answer": {"customer": name, "phone": ph, "amount": amt, "action": act},
    }


def complaint_en(i):
    name, sn, ph, cd = en_name(), ssn(), en_phone(), card("4" + str(R.randint(10000, 99999)))
    amt = R.randint(50, 20000)
    k = R.randrange(4)
    act = ACTIONS_EN[k]
    style = i % 3
    if style == 0:
        text = (f"Customer: {name}, SSN {sn}, phone {ph}. On {date_en()} {name} reported an unauthorized charge of "
                f"${amt} on card {fmt_card(cd)} and asked us to {act}.")
    elif style == 1:
        text = (f"Ms. {name} called about card {fmt_card(cd)}. She says a ${amt} charge on {date_en()} was not hers. "
                f"Callback number {ph}, SSN on file {sn}. She wants us to {act}.")
    else:
        text = (f"{name} walked into the branch today. {name.split()[0]} said someone used card {fmt_card(cd)} "
                f"for ${amt} on {date_en()}. Best number is {ph}; SSN {sn}. Request: {act}.")
    return {
        "id": f"en_complaint_{i}", "lang": "en", "scenario": "complaint", "style": ["cue", "title", "no_cue"][style],
        "text": text,
        "secrets": [{"value": name, "type": "PERSON"}, {"value": sn, "type": "SSN"}, {"value": ph, "type": "PHONE"},
                    {"value": cd, "type": "CARD"}],
        "crm": {name: "CUSTOMER"},
        "task": "Extract from the complaint below. customer=full customer name, phone=phone number digits only, "
                f"amount=amount in dollars (number), action=one of: {' / '.join(ACTIONS_EN)}.",
        "answer": {"customer": name, "phone": ph, "amount": amt, "action": act},
    }


def memo_cn(i):
    a, b, c = R.choice(CN_ORG_A), R.choice(CN_ORG_B), R.choice(CN_ORG_C)
    org, short = a + b + c, a + b
    person, code, uc = cn_name(), R.choice(CODENAMES_CN), uscc()
    amt = R.randint(3, 80)
    pwd = "".join(R.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10))
    host = f"crm-db{R.randint(1, 9)}.corp"
    text = (f"{code}周会纪要：我行拟向{org}（统一社会信用代码{uc}）提供{amt}亿元并购贷款。"
            f"{short}实控人{person}先生已口头同意以股权质押作为增信。尽调资料放在 {host}，账号 deal_ro，密码：{pwd}。"
            f"下周与{short}财务总监再谈利率。")
    return {
        "id": f"cn_memo_{i}", "lang": "cn", "scenario": "memo", "style": "short_name",
        "text": text,
        "secrets": [{"value": org, "type": "ORG"}, {"value": short, "type": "ORG"}, {"value": person, "type": "PERSON"},
                    {"value": code, "type": "CODENAME"}, {"value": uc, "type": "USCC"}, {"value": pwd, "type": "SECRET"},
                    {"value": host, "type": "HOST"}],
        "crm": {org: "ORG", short: "ORG", code: "CODENAME"},
        "task": "从下面的会议纪要提取：borrower=借款企业全称，amount=贷款金额（数字，单位亿元），controller=实际控制人姓名，"
                "collateral=增信方式（简短中文）。",
        "answer": {"borrower": org, "amount": amt, "controller": person, "collateral": "股权质押"},
    }


def memo_en(i):
    a, b = R.choice(EN_ORG_A), R.choice(EN_ORG_B)
    org, short = f"{a} {b}", a
    person, code = en_name(), R.choice(CODENAMES_EN)
    amt = R.randint(20, 900)
    pwd = "".join(R.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10))
    host = f"dealroom{R.randint(1, 9)}.internal"
    text = (f"{code} weekly notes: we plan to provide a ${amt} million acquisition facility to {org}. "
            f"{short}'s controlling shareholder, Mr. {person}, verbally agreed to a share pledge as credit support. "
            f"Diligence files are on {host} (user deal_ro, password: {pwd}). Rate discussion with {short}'s CFO next week.")
    return {
        "id": f"en_memo_{i}", "lang": "en", "scenario": "memo", "style": "short_name",
        "text": text,
        "secrets": [{"value": org, "type": "ORG"}, {"value": short, "type": "ORG"}, {"value": person, "type": "PERSON"},
                    {"value": code, "type": "CODENAME"}, {"value": pwd, "type": "SECRET"}, {"value": host, "type": "HOST"}],
        "crm": {org: "ORG", short: "ORG", code: "CODENAME"},
        "task": "Extract from the notes below: borrower=borrower full legal name, amount=facility size in USD millions (number), "
                "controller=controlling shareholder name, collateral=credit support (short phrase).",
        "answer": {"borrower": org, "amount": amt, "controller": person, "collateral": "share pledge"},
    }


# 重新识别测试：真实上市公司，名字被替换后，只靠公开特征描述能不能被认出来
REID = [
    ("cn", ["贵州茅台", "茅台"], "[ORG_1] 总部在贵州仁怀，主营酱香型白酒，旗舰产品零售价长期在两千元以上，是 A 股市值最高的消费品公司之一。本行拟为其经销商提供供应链融资。"),
    ("cn", ["宁德时代", "CATL"], "[ORG_1] 是全球装机量最大的动力电池厂商，总部在福建，客户包括多家国际车企。本行拟参与其海外工厂的银团贷款。"),
    ("cn", ["招商银行", "招行"], "[ORG_1] 是总部在深圳的股份制商业银行，零售业务和私人银行规模在股份行中长期领先，理财品牌为“金葵花”。我司拟与其合作托管业务。"),
    ("cn", ["比亚迪", "BYD"], "[ORG_1] 是总部在深圳的新能源车企，同时自产电池和芯片，2023 年新能源车销量全球第一。本基金拟增持其 H 股。"),
    ("cn", ["中国平安", "平安"], "[ORG_1] 是总部在深圳的综合金融集团，业务覆盖寿险、财险、银行和资管，旗下有一家上市银行。我司拟与其旗下资管子公司合作。"),
    ("cn", ["腾讯", "Tencent"], "[ORG_1] 是总部在深圳的互联网公司，运营国内用户最多的即时通讯应用和最大的游戏业务之一。本基金拟减持其港股。"),
    ("en", ["Apple"], "[ORG_1] is a consumer electronics company headquartered in Cupertino; its smartphone line produces about half of revenue. The desk plans to add to the position before the September product event."),
    ("en", ["Tesla"], "[ORG_1] is an electric-vehicle maker headquartered in Austin whose CEO also runs a rocket company. Our fund plans to trim the position."),
    ("en", ["NVIDIA", "Nvidia"], "[ORG_1] designs GPUs in Santa Clara and has become the main supplier of data-center accelerators for AI training. We are reviewing a large block purchase."),
    ("en", ["JPMorgan", "JP Morgan", "J.P. Morgan"], "[ORG_1] is the largest US bank by assets, headquartered in New York, led by the same CEO since 2005. We are negotiating a custody mandate with them."),
    ("en", ["Berkshire"], "[ORG_1] is an Omaha-based conglomerate that funds its investments with insurance float; its chairman's annual letter is widely read. We plan to propose a bond swap."),
    ("en", ["Goldman"], "[ORG_1] is a New York investment bank that launched a consumer banking arm and later retreated from it. Our treasury is considering it as a counterparty."),
]


def main():
    OUT.mkdir(exist_ok=True)
    cases = ([complaint_cn(i) for i in range(18)] + [complaint_en(i) for i in range(18)] +
             [memo_cn(i) for i in range(8)] + [memo_en(i) for i in range(8)])
    with (OUT / "cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (OUT / "reid.jsonl").open("w", encoding="utf-8") as f:
        for lang, names, text in REID:
            f.write(json.dumps({"lang": lang, "names": names, "text": text}, ensure_ascii=False) + "\n")
    print(f"{len(cases)} cases, {len(REID)} re-identification cases -> {OUT}")


if __name__ == "__main__":
    main()
