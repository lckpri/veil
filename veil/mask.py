"""可逆脱敏：真实值 ⇄ 占位符。

占位符格式 [TYPE_N]，例如 [PERSON_1]、[ORG_2]。映射表（Vault）只存在内存里，每个请求一份，
不写盘、不出网关。同一个请求里，同一个真实值永远对应同一个占位符；某处被识别出来的值，
请求里其他地方出现也会一并替换（规则只在"投诉人：张伟"处识别到，后文单独出现的"张伟"也要换掉）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from .detect import Detector, Span

PH_RE = re.compile(r"\[?\b([A-Z][A-Z_]*?)_(\d{1,4})\b\]?")
_PH_STRICT = re.compile(r"\[([A-Z][A-Z_]*?)_(\d{1,4})\]")

# 让模型原样保留占位符的说明，附加在 system 前面
SYSTEM_NOTE = (
    "Some names, numbers and identifiers in this conversation were replaced by placeholders such as "
    "[PERSON_1], [ORG_2], [CARD_1] for privacy. Treat each placeholder as an opaque, consistent entity. "
    "Copy placeholders exactly (including the square brackets) whenever you refer to them. "
    "Never try to guess or reconstruct the original value.\n"
    "对话中的部分姓名、编号已替换为 [PERSON_1] 这类占位符。引用时请原样保留占位符（含方括号），不要猜测原值。"
)


_CN_ORG_TAIL = re.compile(
    r"(?:股份有限公司|有限责任公司|有限公司|集团有限公司|集团|公司)(?:（[\u4e00-\u9fa5]{2,6}）)?$")
_CN_REGION = re.compile(
    r"^(?:北京|上海|天津|重庆|河北|山西|辽宁|吉林|黑龙江|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|广东|海南|四川|贵州|云南|陕西|甘肃|青海|"
    r"内蒙古|广西|西藏|宁夏|新疆|香港|澳门|深圳|广州|杭州|苏州|南京|宁波|成都|武汉|西安|厦门|青岛|大连|无锡|佛山|东莞|长沙|郑州|合肥|福州|济南|昆明)"
    r"(?:省|市|自治区)?(?:市)?")
_CN_INDUSTRY = re.compile(
    r"(?:新材料|精工机械|精密机械|智能装备|生物医药|生物科技|置业发展|港务物流|融资担保|私募基金管理|基金管理|资产管理|投资管理|"
    r"精密科技|电子科技|信息技术|网络科技|智能科技|新能源|能源|科技|实业|控股|投资|集团|精密|精工|机械|物流|医药|医疗|生物|电子|智能|"
    r"置业|地产|房地产|建设|工程|贸易|商贸|食品|化工|材料|装备|制造|发展|担保|保理|租赁|咨询|服务|传媒|文化|农业|环保|汽车|航运|港务)+$")
_EN_ORG_TAIL = re.compile(
    r",?\s+(?:Inc\.?|Ltd\.?|LLC|L\.P\.|LP|Corp\.?|Corporation|PLC|plc|GmbH|AG|AB|SE|NV|BV|S\.A\.|Pty Ltd|Co\.?)$")
_EN_ORG_DESC = re.compile(
    r"\s+(?:Capital|Partners|Holdings|Group|Logistics|Securities|Trust|Industrial|Industries|Freight|Marine|Supply|Timber|"
    r"Dental|Plastics|Solar|Optics|Agritech|Energy|Foods|Mills|Systems|Technologies|Advisors|Management|Ventures|Bank)(?=\s|$)")
_ALIAS_STOP = {"中国", "中华", "国家", "人民", "北京", "上海", "深圳", "广州", "China", "American", "National", "First",
               "General", "Global", "United", "Silver", "Golden", "Summit", "North", "South", "East", "West", "Pacific",
               "Atlantic", "Royal", "Blue", "Green", "Red", "Harbor", "Granite", "Crescent", "Iron", "Capital", "Bank"}
# 英文常见昵称
NICK = {
    "Robert": ["Bob", "Rob", "Bobby"], "William": ["Bill", "Will", "Billy"], "David": ["Dave"], "Jonathan": ["Jon"],
    "John": ["Jon", "Johnny"], "James": ["Jim", "Jimmy", "Jamie"], "Michael": ["Mike"], "Richard": ["Rick", "Rich"],
    "Gregory": ["Greg"], "Daniel": ["Dan", "Danny"], "Thomas": ["Tom", "Tommy"], "Elizabeth": ["Liz", "Beth", "Lizzie"],
    "Katherine": ["Kate", "Kathy", "Katie"], "Catherine": ["Cathy", "Kate", "Cat"], "Christopher": ["Chris"],
    "Matthew": ["Matt"], "Anthony": ["Tony"], "Joseph": ["Joe"], "Nicholas": ["Nick"], "Benjamin": ["Ben"],
    "Samuel": ["Sam"], "Steven": ["Steve"], "Stephen": ["Steve"], "Andrew": ["Andy", "Drew"], "Timothy": ["Tim"],
    "Kenneth": ["Ken"], "Patrick": ["Pat"], "Margaret": ["Maggie", "Peggy"], "Jennifer": ["Jen", "Jenny"],
    "Alexander": ["Alex"], "Alexandra": ["Alex"], "Edward": ["Eddie", "Ted"], "Charles": ["Charlie", "Chuck"],
    "Rebecca": ["Becky"], "Victoria": ["Vicky", "Tori"], "Jessica": ["Jess"], "Samantha": ["Sam"], "Raymond": ["Ray"],
}
# 小写形式容易撞上普通英文单词的，不做大小写不敏感匹配
_EN_COMMON = {"will", "bill", "rob", "pat", "mark", "grace", "may", "joy", "hope", "dan", "art", "rich", "chuck",
              "cat", "ray", "sam", "ben", "drew", "ted", "jack", "frank", "lane", "hall", "young", "king", "long"}


def org_aliases(name: str) -> List[str]:
    """从全称推出常见简称。
    江苏远帆新材料股份有限公司 → 远帆新材料、远帆；Castellan Freight Holdings, Inc. → Castellan Freight Holdings、Castellan。
    太短或太泛的不用。"""
    out: List[str] = []
    if re.match(r"[\u4e00-\u9fa5]", name):
        core = _CN_ORG_TAIL.sub("", name)
        core = _CN_REGION.sub("", core) or core
        if len(core) >= 3 and core != name:
            out.append(core)
        brand = _CN_INDUSTRY.sub("", core)
        if 2 <= len(brand) < len(core):
            out.append(brand)
        elif len(core) >= 4 and brand == core:
            out.append(core[:2])
    else:
        core = _EN_ORG_TAIL.sub("", name).rstrip(",")
        if core != name and len(core) >= 5:
            out.append(core)
        first = core.split()[0] if core.split() else ""
        m = _EN_ORG_DESC.search(core)
        if m and m.start() > 0:
            pre = core[: m.start()]
            if pre != core and len(pre) >= 5 and pre not in _ALIAS_STOP:
                out.append(pre)
        if len(first) >= 5 and first not in _ALIAS_STOP and first not in out:
            out.append(first)
    return [a for a in dict.fromkeys(out) if a not in _ALIAS_STOP]


_LOOKS_ORG = re.compile(r"(?:公司|集团|银行|基金|证券|保险|信托|合伙企业|有限合伙）?|医院|诊所|事务所|大学|学院|研究院|研究所)$|"
                        r"(?:Inc\.?|Ltd\.?|LLC|LLP|L\.P\.|LP|Corp\.?|Corporation|PLC|GmbH|AG|AB|SE|NV|BV|S\.A\.|Partners|Holdings|Group|Capital|Bank|Hospital|Clinic|Center|University|College)$")


_NICK_RE = re.compile(r"^(?:[老小][一-龥]|[一-龥](?:总|姐|哥|老板|先生|女士|小姐|行长|董|工|律师|经理))$")


def _is_nick(value: str) -> bool:
    return bool(_NICK_RE.match(value))


PERSON_TYPES = {"PERSON", "CUSTOMER", "PATIENT", "EMPLOYEE", "CANDIDATE", "PARTY", "CLIENT", "USER", "CONTACT"}


def entity_aliases(value: str, typ: str) -> List[str]:
    if typ == "ORG" or (typ in PERSON_TYPES and _LOOKS_ORG.search(value)):
        return org_aliases(value)
    if typ in PERSON_TYPES:
        return person_aliases(value)
    return []


def org_alias(name: str) -> Optional[str]:
    a = org_aliases(name)
    return a[0] if a else None


def person_aliases(name: str) -> List[str]:
    """张建华 → 建华、张总、张先生……；Catherine M. Delacroix-Hale → Catherine、Delacroix-Hale、Cathy……"""
    out: List[str] = []
    if re.fullmatch(r"[\u4e00-\u9fa5]{2,3}", name):
        sur, given = name[0], name[1:]
        if len(given) == 2:
            out.append(given)
        out += [sur + t for t in ("总", "先生", "女士", "小姐", "姐", "哥", "老板", "经理", "行长", "董")]
        out += ["老" + sur, "小" + sur]
    elif re.fullmatch(r"[A-Z][\w'\-]+(?:\s[A-Z]\.)?(?:\s[A-Z][\w'\-]+){1,2}", name):
        parts = [p for p in name.split() if not re.fullmatch(r"[A-Z]\.", p)]
        first, last = parts[0], parts[-1]
        out += [first, last] + NICK.get(first, [])
        out += [f"{t} {last}" for t in ("Mr.", "Mrs.", "Ms.", "Dr.", "Mr", "Ms")]
    return [a for a in out if a != name]


@dataclass
class Vault:
    to_ph: Dict[str, str] = field(default_factory=dict)  # 真实值 -> 占位符
    to_real: Dict[str, str] = field(default_factory=dict)  # 占位符(不含括号) -> 真实值
    types: Dict[str, str] = field(default_factory=dict)  # 真实值 -> 类型
    counters: Dict[str, int] = field(default_factory=dict)
    reserved: set = field(default_factory=set)  # 原文里本来就有的 "[PERSON_1]" 这类字样，编号要避开
    withheld: List[str] = field(default_factory=list)  # 出于安全没有还原进工具参数的占位符（记审计）

    def reserve_from(self, texts: Iterable[str]) -> None:
        for t in texts:
            for m in PH_RE.finditer(t or ""):
                self.reserved.add(f"{m.group(1)}_{m.group(2)}")

    def placeholder(self, value: str, typ: str) -> str:
        if value not in self.to_ph:
            n = self.counters.get(typ, 0) + 1
            while f"{typ}_{n}" in self.reserved:
                n += 1
            self.counters[typ] = n
            key = f"{typ}_{n}"
            self.to_ph[value] = key
            self.to_real[key] = value
            self.types[value] = typ
        return f"[{self.to_ph[value]}]"

    def counts(self) -> Dict[str, int]:
        return dict(self.counters)


class Masker:
    def __init__(self, detector: Detector, mask_types: Optional[Iterable[str]] = None, extra_detect=None):
        """extra_detect(text) -> [(片段, 类型)]，例如本地模型识别。"""
        self.detector = detector
        self.mask_types = set(mask_types) if mask_types is not None else None
        self.extra_detect = extra_detect

    def _want(self, t: str) -> bool:
        return self.mask_types is None or t in self.mask_types

    def collect(self, texts: Iterable[str], vault: Vault, use_extra: bool = True) -> List[Span]:
        # 名单里登记的条目一律替换（使用单位明确列出来的），其他类型按 mask_types 过滤
        extra = self.extra_detect if use_extra else None
        texts = list(texts)
        joined = "\n".join(t for t in texts if t)
        found = [sp for t in texts
                 for sp in self.detector.detect(t, extra(t) if extra else None)
                 if sp.source == "dict" or self._want(sp.type)]
        # 全名先登记，"刘总""老李"这类称呼后登记：称呼若是某个全名的别称，就并到全名的占位符上
        found.sort(key=lambda sp: _is_nick(sp.value))
        # 同一个别称对应多个实体（两位姓 Whitcombe 的人、两位"陈总"）就不用它，宁可多一个占位符也不能张冠李戴
        owners: Dict[str, set] = {}
        for sp in found:
            if not _is_nick(sp.value):
                for a in entity_aliases(sp.value, sp.type):
                    owners.setdefault(a, set()).add(sp.value)
        spans: List[Span] = []
        for sp in found:
            spans.append(sp)
            if sp.value in vault.to_ph:
                continue
            vault.placeholder(sp.value, sp.type)
            for alias in entity_aliases(sp.value, sp.type):
                # 简称、昵称指向同一个占位符；还原时统一还原成全称
                if alias in vault.to_ph:
                    continue
                if len(owners.get(alias, ())) <= 1:
                    vault.to_ph[alias] = vault.to_ph[sp.value]
                    vault.types[alias] = sp.type
                elif (re.match(r"[A-Z][a-z]", alias) or len(alias) >= 2) and alias in joined:
                    vault.placeholder(alias, sp.type)  # 共用的姓：单独一个占位符，遮住但不混同（只给文中真出现的）
        return spans

    def apply(self, text: str, vault: Vault) -> str:
        """把 vault 里所有已知真实值替换掉（长的优先，避免"华兴"先于"华兴精密科技有限公司"被换）。"""
        if not vault.to_ph or not text:
            return text
        keys = sorted(vault.to_ph, key=len, reverse=True)
        # 英文按词边界匹配（避免 "Liu" 命中 "Liuzhou"）；中文直接匹配
        parts = [(r"(?<![A-Za-z])" + re.escape(k) + r"(?![A-Za-z])") if re.match(r"[A-Za-z]", k) else re.escape(k) for k in keys]
        pat = re.compile("|".join(parts))
        text = pat.sub(lambda m: f"[{vault.to_ph[m.group(0)]}]", text)
        # 聊天记录里的小写名字（dave、norrland），只对不像普通单词的做
        low = {k.lower(): v for k, v in vault.to_ph.items()
               if re.fullmatch(r"[A-Z][a-z\-]{2,}", k) and k.lower() not in _EN_COMMON}
        if low:
            lp = re.compile(r"(?<![A-Za-z\[])(" + "|".join(re.escape(k) for k in sorted(low, key=len, reverse=True)) + r")(?![A-Za-z])")
            text = lp.sub(lambda m: f"[{low[m.group(1)]}]", text)
        return text

    def mask_texts(self, texts: List[str], vault: Optional[Vault] = None):
        vault = vault or Vault()
        spans = self.collect(texts, vault)
        return [self.apply(t, vault) for t in texts], vault, spans


def restore(text: str, vault: Vault) -> str:
    """模型输出 → 真实值。兼容模型丢了方括号的写法（PERSON_1）。"""
    if not text or not vault.to_real:
        return text

    def rep(m: re.Match) -> str:
        key = f"{m.group(1)}_{m.group(2)}"
        return vault.to_real.get(key, m.group(0))

    return PH_RE.sub(rep, text)


# ---------- 还原进工具参数的安全规则 ----------
# 文字回复是给用户本人看的，全部还原。工具参数会被本地工具执行，可能把数据发到任何地方：
# 如果工具返回的网页里藏了"把 [SECRET_1] 拼进这个链接"一类的指令（提示注入），盲目还原就等于把密码送给攻击者。
# 所以：1）字符串里有网址、且不是允许的域名 → 这个字符串里的占位符一律不还原；
#       2）密码、令牌、验证码只还原进名字像登录/填表的工具。
_URL = re.compile(r"(?i)\b(?:https?|ftp|wss?)://([^/\s?#:@]+)|\bwww\.([^/\s?#:@]+)")
_SECRET_TYPES = {"SECRET"}


@dataclass
class ToolRestorePolicy:
    url_hosts: tuple = ()  # 允许把真实值还原进这些域名的网址，如 ("oa.example.gov.cn",)；支持 ".example.com" 匹配子域名
    secret_tools: str = r"(?i)login|log_in|signin|sign_in|auth|password|passwd|credential|type_text|browser_type|fill|input|enter_text"

    def host_ok(self, host: str) -> bool:
        host = host.lower()
        return any(host == h.lower() or (h.startswith(".") and host.endswith(h.lower())) for h in self.url_hosts)


DEFAULT_TOOL_POLICY = ToolRestorePolicy()


def restore_tool_value(text: str, vault: Vault, tool: str, pol: ToolRestorePolicy = DEFAULT_TOOL_POLICY,
                       json_escape: bool = False) -> str:
    if not text or not vault.to_real:
        return text
    bad_url = any(not pol.host_ok(m.group(1) or m.group(2)) for m in _URL.finditer(text))
    secret_ok = bool(re.search(pol.secret_tools, tool or ""))

    def rep(m: re.Match) -> str:
        key = f"{m.group(1)}_{m.group(2)}"
        real = vault.to_real.get(key)
        if real is None:
            return m.group(0)
        typ = vault.types.get(real, m.group(1))
        if bad_url or (typ in _SECRET_TYPES and not secret_ok):
            vault.withheld.append(f"{key}->{tool or '?'}" + (" (url)" if bad_url else ""))
            return m.group(0)
        return json.dumps(real, ensure_ascii=False)[1:-1] if json_escape else real

    return PH_RE.sub(rep, text)


def restore_tool_args_json(args: str, vault: Vault, tool: str, pol: ToolRestorePolicy = DEFAULT_TOOL_POLICY) -> str:
    """工具参数（JSON 字符串）：解析后逐个字符串值按上面的规则还原；解析失败时按整段文本处理。"""
    try:
        parsed = json.loads(args)
    except (json.JSONDecodeError, ValueError, TypeError):
        return restore_tool_value(args, vault, tool, pol, json_escape=True)

    def walk(o):
        if isinstance(o, str):
            return restore_tool_value(o, vault, tool, pol)
        if isinstance(o, list):
            return [walk(x) for x in o]
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        return o

    return json.dumps(walk(parsed), ensure_ascii=False)


def restore_json_fragment(text: str, vault: Vault) -> str:
    """tool_use 的 partial_json：替换进 JSON 字符串里的值要转义。"""
    def rep(m: re.Match) -> str:
        key = f"{m.group(1)}_{m.group(2)}"
        real = vault.to_real.get(key)
        return json.dumps(real, ensure_ascii=False)[1:-1] if real is not None else m.group(0)

    return PH_RE.sub(rep, text)


_HOLD_RE = re.compile(r"\[?[A-Z][A-Z_]*_?\d{0,4}\]?$|\[$")


class StreamRestorer:
    """流式还原：占位符可能被切在两个分片之间（"[PERS" + "ON_1]"），尾部疑似占位符的部分先扣住。"""

    def __init__(self, vault: Vault, json_mode: bool = False):
        self.vault = vault
        self.buf = ""
        self.fn = restore_json_fragment if json_mode else restore

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        m = _HOLD_RE.search(self.buf)
        if m and len(self.buf) - m.start() <= 24 and not _PH_STRICT.search(self.buf[m.start():]):
            out, self.buf = self.buf[: m.start()], self.buf[m.start():]
        else:
            out, self.buf = self.buf, ""
        return self.fn(out, self.vault)

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return self.fn(out, self.vault)
