"""敏感信息识别（不区分行业）。

四层识别，按可靠性从高到低：
1. 名单：使用单位自己的客户、患者、员工、项目代号等（来自 CRM / HIS / HR 系统），精确匹配，最可靠。
2. 带校验位的号码：身份证、银行卡（Luhn）、统一社会信用代码、IBAN（mod-97），校验通过才算。
3. 规则：电话、邮箱、密钥、连接串、内网地址、带标签的各类编号（病历号、工号、案号……）、
   带上下文提示的人名、带后缀的机构名。
4. 本机模型（可选，见 local_llm.py）：补规则漏掉的人名和机构名。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    type: str
    value: str
    source: str  # dict / checksum / rule


# ---------- 校验函数 ----------

def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_ID_W = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
_ID_C = "10X98765432"


def cn_id_ok(s: str) -> bool:
    s = s.upper()
    if len(s) != 18 or not s[:17].isdigit():
        return False
    return _ID_C[sum(int(a) * b for a, b in zip(s[:17], _ID_W)) % 11] == s[17]


_USCC_CH = "0123456789ABCDEFGHJKLMNPQRTUWXY"
_USCC_W = [1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28]


def uscc_ok(s: str) -> bool:
    """统一社会信用代码（GB 32100-2015）。"""
    s = s.upper()
    if len(s) != 18 or any(c not in _USCC_CH for c in s):
        return False
    total = sum(_USCC_CH.index(c) * w for c, w in zip(s[:17], _USCC_W))
    return _USCC_CH[(31 - total % 31) % 31] == s[17]


def iban_ok(s: str) -> bool:
    s = re.sub(r"\s", "", s).upper()
    if not (15 <= len(s) <= 34):
        return False
    r = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in r)) % 97 == 1


# ---------- 规则 ----------

_CN = r"一-龥"
# Python 的 \b 把汉字当作单词字符，"系统docsrv01.corp" 里 d 前面没有 \b。ASCII 串用这两个边界
_AB = r"(?<![A-Za-z0-9_])"
_AE = r"(?![A-Za-z0-9_])"
SURNAMES = set(
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
)
# 人名后面常跟的称谓 / 前面常跟的提示词
_CN_TITLE = r"(?:先生|女士|小姐|经理|总监|总经理|行长|董事长|主任|老师|律师|会计师|总|同志|医生|大夫|护士长|护士|医师|药师|法官|检察官|书记员|教授|博士|工程师|主管|组长)"
_CN_CUE = (
    r"(?:客户|姓名|联系人|申请人|投诉人|借款人|担保人|法定代表人|法人|经办人|户名|持卡人|签字人|收款人|付款人|"
    r"患者|病人|就诊人|患儿|家属|监护人|主治医生|主治医师|主管医生|责任护士|"
    r"当事人|原告|被告|上诉人|被上诉人|申请执行人|被执行人|第三人|代理人|委托代理人|辩护人|证人|嫌疑人|犯罪嫌疑人|被告人|"
    r"员工|职工|候选人|应聘者|面试者|离职员工|入职员工|直属上级|汇报对象|推荐人|"
    r"提交人|作者|审核人|报告人|负责人|处理人|值班人)[:：\s]*"
)
_ORG_SUFFIX = (
    r"(?:股份有限公司|有限责任公司|有限公司|集团|农村商业银行|商业银行|银行|证券|基金管理|基金|信托|保险|资产管理|"
    r"投资|控股|科技|实业|合伙企业(?:（有限合伙）)?|"
    r"医院|卫生院|社区卫生服务中心|诊所|门诊部|体检中心|律师事务所|会计师事务所|事务所|"
    r"大学|学院|研究院|研究所|工作室|物流|速运|快递|咨询|网络|数据中心|贸易|商贸|传媒|药业|制药|置业|软件|电器|酒店)"
)
# 机构名前面常见的连接词，用来切掉吸进来的前文
_ORG_STOP = "与和向在由对从是的了把被给为及同跟据经将于自至该本我其该位家"
_EN_ORG = (
    r"\b(?:[A-Z][A-Za-z&'\-]{1,30}\s){0,3}[A-Z][A-Za-z&'\-]{1,30},?\s"
    r"(?:Co\.,?\s?Ltd\.?|Co\.|Inc\.?|Ltd\.?|LLC|LLP|L\.P\.|LP|Corp\.?|Corporation|PLC|plc|GmbH|AG|AB|SE|NV|BV|S\.A\.|Pty Ltd|Bank|Capital|Partners|Holdings|Group|Securities|Asset Management|Trust|Family Office|"
    r"Hospital|Clinic|Medical Center|Health System|Healthcare|Law Group|Law Firm|University|College)\b"
)
_EN_NAME_CUE = (
    r"(?:(?:Dear\s+)?(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+|(?:Dear|Client|Customer|Name|Borrower|Applicant|Account holder|Cardholder|Signed by|Contact|"
    r"Patient|Pt|Guardian|Next of kin|Attending|Physician|Nurse|Plaintiff|Defendant|Petitioner|Respondent|Claimant|"
    r"Witness|Counsel|Attorney|Employee|Candidate|Interviewee|Manager|Reports to|Author|Reporter|Assignee|Reviewer|Owner|On-call)[:\s]+)"
)
_EN_NAME = r"(?!(?:Mr|Mrs|Ms|Miss|Dr|Prof)\b)[A-Z][a-z]+(?:[\s\-][A-Z][a-z]+){0,2}"

# 人名前常见的角色/关系词：经办柜员王磊、客户经理马骏、我老公刘志刚
_CN_ROLE = (
    r"(?:柜员|客户经理|理财经理|大堂经理|经理|负责人|董秘|董事长|总经理|总裁|副总|创始人|实控人|实际控制人|法定代表人|法人代表|"
    r"老公|老婆|丈夫|妻子|儿子|女儿|父亲|母亲|发件人|收件人|抄送|担保人|保证人|反担保方为|反担保人|申请人|联系人|业务员|"
    r"坐席|专员|分析师|首席|审批人|复核人|经办人|对接人|主治医生|主治医师|主刀医生|管床医生|责任护士|值班医生|"
    r"承办法官|审判长|书记员|代理律师|辩护律师|对方律师|HRBP|招聘专员|面试官|直属上级|部门负责人|"
    r"开发|测试|运维|值班|提交人|审核人|负责人)"
)
_EN_FIRST = (
    "James John Robert Michael William David Richard Joseph Thomas Charles Christopher Daniel Matthew Anthony Mark "
    "Donald Steven Paul Andrew Joshua Kenneth Kevin Brian George Timothy Ronald Edward Jason Jeffrey Ryan Jacob Gary "
    "Nicholas Eric Jonathan Stephen Larry Justin Scott Brandon Benjamin Samuel Gregory Alexander Frank Patrick Raymond "
    "Jack Dennis Jerry Tyler Aaron Jose Adam Nathan Henry Douglas Zachary Peter Kyle Ethan Walter Noah Jeremy Christian "
    "Keith Roger Terry Gerald Harold Sean Austin Carl Arthur Lawrence Dylan Jesse Jordan Bryan Billy Joe Bruce Gabriel "
    "Logan Albert Willie Alan Juan Wayne Elijah Randy Roy Vincent Ralph Eugene Russell Bobby Mason Philip Louis Marcus "
    "Owen Theodore Tomás Carlos Luis Miguel Kwame Raj Arjun Rahul Wei Ming Hiroshi Kenji Omar Ali Ahmed Ivan Dmitri Lars Hans "
    "Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Lisa Nancy Betty Margaret Sandra Ashley "
    "Kimberly Emily Donna Michelle Carol Amanda Dorothy Melissa Deborah Stephanie Rebecca Sharon Laura Cynthia Kathleen "
    "Amy Angela Shirley Anna Brenda Pamela Emma Nicole Helen Samantha Katherine Christine Debra Rachel Carolyn Janet "
    "Catherine Maria Heather Diane Ruth Julie Olivia Joyce Virginia Victoria Kelly Lauren Christina Joan Evelyn Judith "
    "Megan Andrea Cheryl Hannah Jacqueline Martha Gloria Teresa Ann Sara Madison Frances Kathryn Janice Jean Abigail "
    "Alice Judy Sophia Grace Denise Amber Doris Marilyn Danielle Beverly Isabella Theresa Diana Natalie Brittany "
    "Charlotte Marie Kayla Alexis Lori Eleanor Nina Priya Ingrid Mei Yuki Fatima Aisha Elena Sofia Chloe Zoe Maya"
)
_SURNAME_CLS = "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔汤"
_EN_FIRST_RE = "|".join(sorted(set(_EN_FIRST.split()), key=len, reverse=True))
# 公开机构：作为市场评论、利率对比提到时不算敏感（真是客户的话，在字典里登记即可覆盖这条规则）
PUBLIC_ORGS = (
    "工商银行 建设银行 农业银行 中国银行 交通银行 邮储银行 招商银行 浦发银行 中信银行 民生银行 兴业银行 光大银行 华夏银行 平安银行 "
    "广发银行 浙商银行 北京银行 上海银行 江苏银行 宁波银行 国家开发银行 国开行 进出口银行 农业发展银行 中国人民银行 人民银行 央行 "
    "中信证券 华泰证券 国泰君安 海通证券 招商证券 中金公司 中国平安 中国人寿 中国太保 贵州茅台 宁德时代 比亚迪 腾讯 阿里巴巴 "
    "Chase JPMorgan Wells Fargo Citibank Citi Bank of America Goldman Sachs Morgan Stanley HSBC Barclays UBS Fidelity Vanguard "
    "BlackRock Schwab Amazon Apple Microsoft NVIDIA Tesla Google Meta "
    "国家金融监督管理总局 金融监管总局 银保监会 证监会 中国证监会 国家外汇管理局 外汇局 上交所 深交所 北交所 港交所 中登公司 "
    "国家卫生健康委员会 国家卫健委 卫健委 国家医保局 医保局 疾控中心 最高人民法院 最高人民检察院 人力资源和社会保障局 人社局 社保局 "
    "AWS Azure GitHub GitLab Slack Jira Confluence Okta Datadog Salesforce Workday Epic Cerner FDA CDC CMS EEOC SEC"
).split()
_ORG_GENERIC_EXTRA = {"手机银行", "网上银行", "网银", "电子银行", "直销银行", "个人银行", "企业银行", "私人银行", "开户银行", "收款银行", "付款银行"}

RULES = [
    # (type, pattern, validator)
    ("SECRET", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[bp]-[A-Za-z0-9\-]{10,})\b"), None),
    # 私钥块、JWT、带凭据的连接串、Bearer 令牌
    ("SECRET", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), None),
    ("SECRET", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"), None),
    ("SECRET", re.compile(r"(?i)\b[a-z][a-z0-9+]{1,15}://[^\s:/@]*:([^\s@/]{3,})@"), "group1"),
    # 用户名、服务账号：URL 里的 user、user=xxx、"xxx 账号"、"service account xxx"、"login is xxx / ..."、"as xxx with"
    ("ACCOUNT", re.compile(r"(?i)\b[a-z][a-z0-9+]{1,15}://([^\s:/@]+):[^\s@/]*@"), "group1"),
    ("ACCOUNT", re.compile(r"(?i)[?&;](?:user(?:name)?|uid|login|account)=([^&\s;#]{2,40})"), "group1"),
    ("ACCOUNT", re.compile(r"(?i)(?:user(?:name)?|login(?: is| as)?|account|service account|svc account|服务账号|账号|帐号|用户名?|登录名)\s*(?:=|:|：|is|为)?\s*[`'\"(（]?([a-z][a-z0-9]*(?:[._\-][a-z0-9]+)+)"), "uname"),
    ("ACCOUNT", re.compile(r"(?<![A-Za-z0-9_.\-])([a-z][a-z0-9]*(?:[_\-][a-z0-9]+)+)\s*(?:账号|帐号|用户|账户|account)"), "uname"),
    ("ACCOUNT", re.compile(r"(?i)\bas\s+([a-z][a-z0-9]*(?:[_\-][a-z0-9]+)+)\s+(?:with|using|via)\b"), "uname"),
    ("SECRET", re.compile(r"(?i)\bBearer\s+([A-Za-z0-9._\-]{16,})"), "group1"),
    # "password to Xxx""guest pw Xxx""密码改成了 Xxx""API_KEY=xxx"
    ("SECRET", re.compile(r"(?i)(?:password|passwd|pwd|pw|passcode|密码|口令)\s*(?:(?:was\s+)?(?:reset|changed|set|updated)\s+)?(?:to|改成了?|改为|设为|设置为|重置为)\s*[:：]?\s*([^\s,，;；。、）)\u4e00-\u9fa5]{6,}?)(?=[.。]?(?:[\s,，;；。、）)\u4e00-\u9fa5]|$))"), "group1"),
    ("SECRET", re.compile(r"(?i)\b[A-Z0-9_]*(?:API[_-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|ACCESS[_-]?KEY)[A-Z0-9_]*\s*[=:]\s*[\"']?([^\s\"']{8,})"), "group1"),
    ("SECRET", re.compile(r"(?i)(?:password|passwd|pwd|pw|passcode|密码|口令|secret|token|api key|apikey)(\s*(?:是|为|is|:|：|=))?\s*([^\s,，;；。、）)一-龥]{4,}?)(?=[.。]?(?:[\s,，;；。、）)一-龥]|$))"), "pw_after_word"),
    ("SECRET", re.compile(r"\b[a-z]{2,8}_(?:live|test|prod|svc|tok|key|sk|pat)_[A-Za-z0-9]{12,}\b"), None),
    # 账号+密码成对出现："账号 alice 密码 xxx" 已由上面的规则处理；这里处理 "alice / Abc#2026xy""user: jdoe, Qw9!kLm2" 这类
    ("SECRET", re.compile(r"(?i)(?:账号|帐号|用户名|用户|登录名|工号|user(?:name)?|login|id)\s*[:：=]?\s*[\w.\-@]{2,40}\s*(?:[/／|]|[,，;；]\s*|\s+)\s*([^\s/／|,，;；。、]{6,64})"), "cred"),
    ("SECRET", re.compile(r"(?<![\w/:.])[\w.\-@]{2,40}\s*[/／]\s*([^\s/／|,，;；。、]{6,64})(?![\w/])"), "cred_login"),
    # 有登录意图时，单独出现的"像密码"的字符串：同时含小写、数字，以及大写或符号
    ("SECRET", re.compile(r"(?<![\w@/\\.:\-])([A-Za-z0-9!@#$%^&*()_+=\-?.~]{8,64})(?![\w@/\\])"), "pw_login"),
    # 社交和即时通讯账号：微信 laowang_9527、WeChat: user_88、QQ 123456789
    ("ACCOUNT", re.compile(r"(?i)(?<![A-Za-z0-9])(?:微信号?|vx|wx|WeChat(?: ID)?|QQ号?|钉钉号?|飞书|Telegram|WhatsApp|LINE ID|Skype|Signal)(?:\s*[:：]\s*|\s+|\s*[(（]\s*)([A-Za-z0-9_.@+][A-Za-z0-9_\-.@+]{3,29})"), "handle"),
    # 验证码、一次性密码：验证码 582913、the code just came in, it's 573920、OTP: 4471
    ("SECRET", re.compile(r"(?:验证码|校验码|动态码|动态密码|短信码)[^\d\n]{0,8}(\d{4,8})(?!\d)"), "group1"),
    ("SECRET", re.compile(r"(?i)(?<!error )(?<!status )(?<!zip )(?<!postal )(?<!area )(?<!promo )(?<!discount )"
                          r"\b(?:otp|one[- ]time (?:pass)?code|verification code|security code|sms code|2fa code|auth code|code)\b"
                          r"[^\d\n]{0,25}?\b(\d{4,8})\b"), "group1"),
    ("EMAIL", re.compile(r"(?<![/A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"), "email"),
    ("CN_ID", re.compile(r"(?<![0-9])\d{6}[ \-]?\d{8}[ \-]?\d{3}[\dXx](?![0-9A-Za-z])"), "cn_id"),
    ("USCC", re.compile(r"(?<![0-9A-Z])[0-9A-HJ-NPQRTUWXY]{2}\d{6}[0-9A-HJ-NPQRTUWXY]{10}(?![0-9A-Z])"), uscc_ok),
    ("CARD", re.compile(r"(?<![0-9])(?:\d[ \-]?){12,18}\d(?![0-9])"), "luhn"),
    ("ACCOUNT", re.compile(
        r"(?i)(?:资金账号|证券账号|账号|帐号|账户|帐户|户号|卡号|保单号|"
        r"\b(?:brokerage\s+|checking\s+|savings\s+|loan\s+)?(?:acct|account|a/c)\.?(?:\s*(?:no\.?|number|#))?|"
        r"\b(?:full|cd|loan|policy)\s+no\.?)\s*[:：#]?\s*"
        r"(?-i:([0-9A-Z][0-9A-Z \-]{5,24}[0-9]))"), "account"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), None),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b"), "iban"),
    # 公文/文书编号：沪公(浦)刑立字〔2024〕1187号、京人社函〔2024〕12号
    ("CASE_NO", re.compile(r"[一-龥()（）]{2,14}[〔\[［]\d{4}[〕\]］]\d{1,6}号"), "docno"),
    # 单独的 "ID"：Agent ID A10372、ID 61844
    ("ID_NO", re.compile(r"(?<![A-Za-z])ID\s*(?:no\.?|#)?\s*[:#：]?\s*([A-Z]{0,3}-?\d{4,10})(?![A-Za-z0-9])"), "group1"),
    # 数据里的编号键：id=88231、uid:80231、member_no M-0045821、user_id: 7782
    ("ID_NO", re.compile(r"(?i)(?<![A-Za-z0-9_])(?:id|uid|user_?id|member_?(?:no|id)|emp_?(?:no|id)|patient_?id|mrn|customer_?id|cust_?id)\s*[=:：]?\s*([A-Za-z]{0,3}-?\d{3,12})(?![A-Za-z0-9])"), "group1"),
    # 拼音写法的案号：(2024) Jing 0105 Xing Chu 1182；仲裁案号：沪劳人仲(2024)办字第3367号
    ("CASE_NO", re.compile(r"[(（]\d{4}[)）]\s?[A-Z][a-z]{1,8}\s?\d{2,6}\s?(?:[A-Z][a-z]{1,8}\s?){1,3}\d{1,6}(?:\s?Hao)?"), None),
    ("CASE_NO", re.compile(r"[\u4e00-\u9fa5]{2,10}[（(]\d{4}[)）][\u4e00-\u9fa5]{0,6}第?\d{1,6}号"), "docno"),
    # 中国法院案号：（2024）京0105民初12345号
    ("CASE_NO", re.compile(r"[（(]\d{4}[）)][\u4e00-\u9fa5]{1,2}\d{2,6}[\u4e00-\u9fa5]{1,4}\d{1,6}号(?:之[一二三四五六七八九十]+)?"), None),
    # 带标签的编号：病历号、住院号、工号、护照号、Patient ID、Employee ID、MRN……标签决定它和某个人挂钩
    ("ID_NO", re.compile(
        r"(?i)(?:病历号|病案号|住院号|门诊号|就诊卡号|就诊号|医保卡号|医保号|社保卡号|社保号|健康卡号|床号|"
        r"工号|员工编号|员工号|职工号|人员编号|学号|考生号|护照号码?|港澳通行证号?|驾驶证号|执业证号|执业证书编号|律师证号|会员号|"
        r"\bMRN|\bmedical record(?: number| no\.?)?|\bpatient (?:ID|no\.?|number)|\bmember ID|\bpolicy (?:ID|number)|"
        r"\bemployee (?:ID|no\.?|number)|\bstaff ID|\bbadge(?: no\.?| #)?|\bpassport(?: no\.?| number)?|"
        r"\bdriver'?s licen[cs]e(?: no\.?| number)?|\bNPI|\bbar (?:no\.?|number)|\bstudent ID|"
        r"合同编号|协议编号|合同号|保单号|理赔号|报案号|赔案号|立案编号|案件编号|档案号|客户号|会员编号|坐席号?|"
        r"证明编号|证书编号|证件号码?|执照号|资格证号|\bEID|\bstaff (?:no\.?|number|#)|\bcert(?:ificate)? (?:no\.?|number|#)|"
        r"\blicen[cs]e (?:no\.?|number|#)|\bpermit (?:no\.?|number|#)|"
        r"\bemp(?:loyee)?\.?(?:\s*(?:no\.?|#|id))?|\b(?:plan|member|claim|policy|contract|agreement|file|case|matter|"
        r"reference|ref|customer|client) (?:no\.?|number|#|id)|\bclaim|\bagreement)"
        r"\s*[:：#]?\s*(?-i:([A-Z0-9][A-Z0-9\-]{3,20}))"), "group1"),
    ("PHONE", re.compile(r"(?<![0-9])(?:\+?86[\s\-]?)?1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}(?![0-9])"), None),
    ("PHONE", re.compile(r"(?<![0-9])(?:\+1[\s\-.]?)?\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}(?:\s?(?:x|ext\.?)\s?\d{1,5})?(?![0-9])"), None),
    ("PHONE", re.compile(r"(?<![0-9])(?:\+86[\s\-]?)?0\d{2,3}[\s\-]\d{3,4}[\s\-]?\d{4}(?:\s?(?:转|分机|ext\.?|x)\s?\d{1,5})?(?![0-9])"), None),
    # 国际号码：+44 7700 900461、+41 79 555 21 08、+86 10 6278 3355 转 602
    ("PHONE", re.compile(r"(?<![\w+])\+(?:[2-9]\d{0,2}|1|86)[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,4}){2,4}(?:\s?(?:转|分机|ext\.?|x)\s?\d{1,5})?(?!\d)"), None),
    # 街道级地址：……路/街/道 X 号、……小区 X 栋 X 室；123 Main St / 45 Oak Avenue, Apt 3
    ("ADDRESS", re.compile(
        r"(?:[\u4e00-\u9fa5]{2,6}(?:省|自治区|市))?(?:[\u4e00-\u9fa5]{2,6}(?:市|区|县|镇|乡))?[\u4e00-\u9fa5]{1,12}"
        r"(?:路|街|大道|道|巷|弄|胡同)\s?\d{1,5}\s?(?:号|弄)(?:\s?[\u4e00-\u9fa5A-Za-z0-9]{0,12}?(?:\d{1,4}\s?(?:栋|幢|号楼|单元|层|室|号)))*(?:\d{2,5}室?)?"
        r"|[\u4e00-\u9fa5]{2,10}(?:小区|花园|公寓|苑|新村|家园|大厦)\d{1,3}(?:栋|幢|号楼)(?:\d{1,3}单元)?\d{2,5}(?:室|号)?"), "cn_addr"),
    ("ADDRESS", re.compile(
        r"\b\d{1,6}\s(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Terrace|Parkway|Pkwy)\.?"
        r"(?:,?\s(?:Apt|Suite|Ste|Unit|#)\.?\s?[A-Z0-9\-]{1,6})?"), None),
    ("IP", re.compile(r"(?<![\d.])(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)(?:\.\d{1,3}){2,3}(?![\d.])"), None),
    ("HOST", re.compile(r"(?<![A-Za-z0-9_.\-])[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:internal|corp|intra|local|lan|svc\.cluster\.local)(?![A-Za-z0-9_\-])"), None),
    ("HOST", re.compile(r"(?<![A-Za-z0-9_.\-])[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:int|intra|internal|corp|priv|private)\.[a-z0-9\-]+\.[a-z]{2,}(?![A-Za-z0-9_\-])"), None),
    # 域名里带 inner / internal / intra 字样：bill.stg.fanyun-inner.com
    ("HOST", re.compile(r"(?<![A-Za-z0-9_.\-@])(?:[a-z0-9\-]+\.)+[a-z0-9]+-(?:inner|internal|intra|corp|office)\.[a-z]{2,}(?![A-Za-z0-9_\-])"), None),
    # 典型服务器命名：bj-cbs-app03、prod-db-01、sh-k8s-node12
    ("HOST", re.compile(r"(?<![A-Za-z0-9_.\-/])[a-z]{2,6}(?:-[a-z0-9]{2,8}){0,3}-(?:app|db|web|api|srv|svc|node|host|cache|redis|mq|kafka|es|gw|lb|vm|k8s|nas|fs|bastion|jump|proxy|mysql|pg|ora)-?\d{1,3}(?![A-Za-z0-9_\-])"), None),
    ("HOST", re.compile(r"\\\\([A-Za-z0-9][A-Za-z0-9\-]{1,30})(?=\\)"), "group1"),
    ("ORG", re.compile(rf"[{_CN}A-Za-z0-9（）()]{{2,16}}?{_ORG_SUFFIX}(?:（[{_CN}]{{2,6}}）)?(?:公司|有限公司)?"), "cn_org"),
    ("ORG", re.compile(_EN_ORG), None),
    ("PERSON", re.compile(rf"{_CN_CUE}([{_CN}]{{2,3}})"), "cn_role"),
    ("PERSON", re.compile(rf"(?=([{_CN}]{{3}}){_CN_TITLE}|([{_CN}]{{2}}){_CN_TITLE})"), "cn_title"),
    ("PERSON", re.compile(rf"{_EN_NAME_CUE}({_EN_NAME})"), "group1"),
    ("PERSON", re.compile(rf"{_CN_ROLE}[:：\s]*([{_CN}]{{2,3}})"), "cn_role"),
    # 老李、小张、王总、李姐、罗老板、赵先生
    ("PERSON", re.compile(rf"(?<![{_CN}])(?:老|小)[{_SURNAME_CLS}](?![{_CN}]{{2}}[:：])"), "nick"),
    ("PERSON", re.compile(rf"[{_SURNAME_CLS}](?:总(?!结|计|共|体|额|量|部|行|公司|监|裁|经理)|姐|哥|老板|先生|女士|小姐|行长|董|工|律师|经理)"), "nick"),
    # 老李（李国栋）、王总（王海东，……）
    ("PERSON", re.compile(rf"(?:(?:老|小)[{_SURNAME_CLS}]|[{_SURNAME_CLS}](?:总|姐|哥|老板|先生|女士))[（(]([{_CN}]{{2,3}}?)[，,）)]"), "cn_name"),
    # 项目代号：Project Falcon、“青鸾”项目、星火项目、代号“磐石”
    ("CODENAME", re.compile(r"\bProject\s+[A-Z][a-z]+\b"), None),
    ("CODENAME", re.compile(rf"[“\"「]([{_CN}A-Za-z]{{2,6}})[”\"」](?=项目|计划|工程)"), "group1"),
    ("CODENAME", re.compile(rf"(?:代号|项目名称?)[为是：:\s]*[“\"「]?([{_CN}A-Za-z]{{2,6}}?)[”\"」]?(?=[，,。；;）)\s]|$)"), "group1"),
    ("CODENAME", re.compile(rf"(?<=[（(【\[\s“])([{_CN}]{{2,4}}?)(?:项目|计划)(?=[）)】\]，,。：:\s”])"), "group1"),
    # 医院简称：东江三院、附一院、市二院
    ("ORG", re.compile(r"(?<![\u4e00-\u9fa5])(?:[\u4e00-\u9fa5]{1,3}[一二三四五六七八九十]院|附[一二三四五六七八九]院?)(?![\u4e00-\u9fa5]{0,1}长)"), None),
    ("ORG", re.compile(r"简称[“\"「『]([^”\"」』]{2,12})[”\"」』]"), "group1"),
    ("PERSON", re.compile(rf"(?:^|[\n\s\]】])([{_CN}]{{2,3}})[:：]"), "cn_name"),
    ("PERSON", re.compile(r"(?<![\w:/.%+\-])@([A-Za-z\u4e00-\u9fa5][\w\u4e00-\u9fa5.\-]{1,15}?)(?=[\s,，:：;；。!！?？)）]|$)"), "group1"),
    ("PERSON", re.compile(rf"\b((?:{_EN_FIRST_RE})(?:\s[A-Z]\.)?(?:\s[A-Z][a-z\u00e0-\u00ff]+(?:-[A-Z][a-z\u00e0-\u00ff]+)?))\b"), "group1"),
]

# 识别出的机构名去掉这些"泛称"，避免把"本行""该银行"当成机构
_ORG_GENERIC = {"银行", "商业银行", "证券", "基金", "保险", "信托", "集团", "科技", "投资", "控股", "公司"}
# 常见非人名的"X 总""X 经理"
# "补办银行卡""希望银行尽快"这类：后缀前面是动词，不是机构
_ORG_BAD_CORE_END = ("希望", "要求", "补办", "尽快", "通知", "联系", "告知", "前往", "办理", "致电", "拨打", "到", "去", "向", "请", "让", "由")
_ORG_BAD_NEXT = "卡账户网柜客流转"
_NOT_NAME = {"客户经理", "总经理", "副总", "部门", "项目", "理财", "大堂", "本人", "对方", "该客户", "我们", "高级", "资深", "初级", "中级", "首席", "助理", "实习", "主管", "主治", "副主任", "主任", "总工", "高工", "专职", "兼职", "值班", "责任", "管床", "主刀", "执业", "注册", "骨干", "全职", "正式", "临时", "外包", "驻场", "项目经理", "产品经理", "高管", "董事", "监事", "司机", "保安", "前台", "柜员", "客户", "用户", "同事", "领导", "上级", "下属", "对方", "家属", "患者", "病人", "孩子", "老人", "女儿", "儿子"}


_ORG_LEAD = re.compile(
    r"(?:客户|卖方|买方|借款人|发行人|对手方|收款方|付款方|收款单位|付款单位|目标公司|标的公司|标的|担保人|保证人|委托人|受托人|"
    r"管理人|托管人|承销商|交易对手|这边|那边|这家|那家|全称|就诊于|转诊至|转至|入住|毕业于|就职于|任职于|供职于|原告|被告|委托)[为是：:\s]*"
    r"|(?<=.)(?P<region>北京|上海|天津|重庆|深圳|广州|杭州|苏州|南京|宁波|成都|武汉|西安|厦门|青岛|江苏|浙江|广东|山东|福建|四川|湖北|湖南|河南|河北|安徽)")


def _cn_org_clean(text: str, m: re.Match) -> Optional[tuple]:
    s, e = m.start(), m.end()
    val = text[s:e]
    # 切掉被吸进来的前文：在最后一个连接词之后开始
    cut = max((val.rfind(ch) for ch in _ORG_STOP), default=-1)
    # 只在后缀之前切
    suffix = re.search(_ORG_SUFFIX, val)
    if suffix and 0 <= cut < suffix.start() and suffix.start() - cut - 1 >= 2:
        s += cut + 1
        val = text[s:e]
    # "这边客户宁波甬兴投资……""卖方北京睿川科技……"：前面吸进了角色词或口语，从地名或角色词之后开始
    # 投资管理有限公司：最先命中的后缀"投资"之后还有"管理有限公司"，延伸到完整的公司后缀
    ext = re.match(rf"[{_CN}]{{0,8}}?(?:股份有限公司|有限责任公司|有限公司|合伙企业(?:（有限合伙）)?)", text[e:])
    if ext and not re.search(r"[，,。；;、\s]", ext.group(0)):
        e += ext.end()
        val = text[s:e]
    for _ in range(3):
        suffix = re.search(_ORG_SUFFIX, val)
        m2 = _ORG_LEAD.search(val[: suffix.start()] if suffix else val)
        if not (m2 and m2.end() < len(val)):
            break
        step = m2.start("region") if m2.group("region") else m2.end()
        if step == 0:
            break
        s += step
        val = text[s:e]
    core = re.sub(_ORG_SUFFIX + r".*$", "", val)
    if len(core) < 2 or val in _ORG_GENERIC or val.endswith(tuple(_ORG_GENERIC_EXTRA)) or core.endswith(_ORG_BAD_CORE_END):
        return None
    for pub in PUBLIC_ORGS:  # "期工商银行""参照工商银行"：结尾是公开机构名就不算
        if val.endswith(pub):
            return None
    if val.endswith("银行") and e < len(text) and text[e] in _ORG_BAD_NEXT:
        return None
    return s, e


_LOGIN_INTENT = re.compile(r"(?i)登录|登陆|登入|登一下|登进|sign[\s-]?(?:me |us )?in|log[\s-]?(?:me |us )?in|logon|credential|凭据|凭证|账密|账号密码|用户名密码")


def _looks_like_password(v: str, strict: bool = False) -> bool:
    """像密码：长度够、字符种类多，且不是日期、编号、网址、路径、普通单词。"""
    if len(v) < 6 or len(v) > 64 or re.search(r"[\u4e00-\u9fa5\s]", v):
        return False
    if re.fullmatch(r"\d{1,4}([/\-.]\d{1,4}){1,2}", v) or re.fullmatch(r"[A-Z]{1,6}-?\d+(?:-\d+)*", v):
        return False  # 日期、工单号
    if re.match(r"(?i)https?|www\.|[a-z]:\\", v) or "@" in v and "." in v.split("@")[-1]:
        return False
    if re.fullmatch(r"[\w\-]+\.[A-Za-z]{1,5}", v) or re.fullmatch(r"(?i)v?\d+(?:\.\d+)+(?:[-+.][\w.]+)?", v):
        return False  # 文件名、版本号
    if re.fullmatch(r"[A-Za-z]+(?:[-_.][A-Za-z]+)*", v):
        return False  # 纯字母单词或带连字符的词组
    if re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)+", v):
        return False  # 分支名、slug：login-v2、feature_x
    kinds = sum(bool(re.search(p, v)) for p in (r"[a-z]", r"[A-Z]", r"\d", r"[^A-Za-z0-9]"))
    if strict:
        return len(v) >= 8 and bool(re.search(r"[a-z]", v)) and bool(re.search(r"\d", v)) and kinds >= 3
    return kinds >= 2 and bool(re.search(r"\d|[^A-Za-z0-9]", v))


_CN_AFTER_NAME = set("已将会说称表示负责作为的在于和与同也还要对向跟让把被来去是有今昨明本先后再又都就才却近直刚正曾仍通经名投咨反")


def _cn_name_ok(name: str) -> bool:
    return 2 <= len(name) <= 3 and name[0] in SURNAMES and name not in _NOT_NAME


class Detector:
    def __init__(self, dictionary: Optional[Dict[str, str]] = None, enabled: Optional[Iterable[str]] = None):
        """dictionary: {实体文本: 类型}，如 {"华兴精密": "ORG", "Project Falcon": "CODENAME"}。"""
        self.dictionary = dict(dictionary or {})
        self.enabled = set(enabled) if enabled else None
        self._dict_re = None
        if self.dictionary:
            keys = sorted(self.dictionary, key=len, reverse=True)
            self._dict_re = re.compile("|".join(re.escape(k) for k in keys))

    def _on(self, t: str) -> bool:
        return self.enabled is None or t in self.enabled

    def detect(self, text: str, extra: Optional[List[tuple]] = None) -> List[Span]:
        """extra：外部识别器（本地模型）给出的 [(片段, 类型)]，优先级最低。"""
        found: List[Span] = []
        for val, t in extra or []:
            if not self._on(t) or is_public_org(val):
                continue
            for m in re.finditer(re.escape(val), text):
                found.append(Span(m.start(), m.end(), t, val, "model"))
        if self._dict_re:
            for m in self._dict_re.finditer(text):
                t = self.dictionary[m.group(0)]
                if self._on(t):
                    found.append(Span(m.start(), m.end(), t, m.group(0), "dict"))
        for t, pat, check in RULES:
            if not self._on(t):
                continue
            for m in pat.finditer(text):
                s, e = m.start(), m.end()
                src = "rule"
                if check == "group1" or check == "cn_name":
                    s, e = m.start(1), m.end(1)
                    if check == "cn_name" and not _cn_name_ok(text[s:e]):
                        continue
                elif check == "nick":
                    pass
                elif check == "cn_id":
                    if not cn_id_ok(re.sub(r"[ \-]", "", m.group(0))):
                        continue
                    src = "checksum"
                elif check == "account":
                    s, e = m.start(1), m.end(1)
                    if sum(ch.isdigit() for ch in m.group(1)) < 6:
                        continue
                elif check == "cn_role":
                    v = m.group(1)
                    # 先试三个字再试两个字：第三个字是常见虚词/动词时只取两个字
                    if len(v) == 3 and (v[2] in _CN_AFTER_NAME or not _cn_name_ok(v)):
                        v = v[:2]
                    if not _cn_name_ok(v):
                        continue
                    s, e = m.start(1), m.start(1) + len(v)
                elif check == "cn_title":
                    # 先试三个字，再试两个字；要求第一个字是常见姓
                    g = 1 if m.group(1) and _cn_name_ok(m.group(1)) else 2 if m.group(2) and _cn_name_ok(m.group(2)) else 0
                    if not g:
                        continue
                    s, e = m.start(g), m.end(g)
                elif check == "cn_addr":
                    # 去掉吸进来的前文（"住在""家住""现住"……）
                    v = text[s:e]
                    cut = max(v.rfind(w) + len(w) for w in ("住在", "家住", "现住", "居住于", "住址", "地址", "位于", "搬到", "：", ":") if w in v) if any(w in v for w in ("住在", "家住", "现住", "居住于", "住址", "地址", "位于", "搬到", "：", ":")) else 0
                    s += cut
                    if e - s < 6:
                        continue
                elif check == "docno":
                    lab = re.match(r".*?(?:仲裁案号|案号|文号|编号|字号|案件号|立案号)[为是：:\s]*", text[s:e])
                    if lab and lab.end() < e - s - 4:
                        s += lab.end()
                elif check == "email":
                    if re.search(r"://[^\s]*$", text[max(0, s - 80):s]):
                        continue  # postgres://user:pass@host 里的 pass@host 不是邮箱
                elif check == "uname":
                    s, e = m.start(1), m.end(1)
                    v = text[s:e]
                    if re.fullmatch(r"[a-z]+(?:-[a-z]+)+", v) and not re.search(r"(?:svc|bot|admin|test|ro|rw|sa)", v):
                        continue  # 普通连字符词组
                elif check == "handle":
                    s, e = m.start(1), m.end(1)
                    v = text[s:e].rstrip(".")
                    e = s + len(v)
                    if not re.search(r"\d|_", v) and len(v) < 6:
                        continue  # "微信 群里""QQ 邮箱"这类不是账号
                elif check in ("cred", "cred_login", "pw_login"):
                    s, e = m.start(1), m.end(1)
                    v = text[s:e].rstrip(".")
                    e = s + len(v)
                    if not _looks_like_password(v, strict=(check == "pw_login")):
                        continue
                    if check != "cred" and not _LOGIN_INTENT.search(text):
                        continue
                elif check == "pw_after_word":
                    s, e = m.start(2), m.end(2)
                    # 有"是 / : / ="这类分隔时照单全收；没有分隔（"password wrong""password goes"）时，后面得像个密码才算
                    if not m.group(1) and not _looks_like_password(text[s:e]):
                        continue
                elif check == "iban":
                    if not iban_ok(m.group(0)):
                        continue
                    src = "checksum"
                elif check == "luhn":
                    digits = re.sub(r"\D", "", m.group(0))
                    if not (13 <= len(digits) <= 19 and luhn_ok(digits)):
                        continue
                    # "+86 139 5521 0937" 是带区号的手机号，碰巧也能通过 Luhn 校验
                    if text[max(0, s - 1):s] == "+" or re.fullmatch(r"861[3-9]\d{9}", digits):
                        continue
                    src = "checksum"
                elif check == "cn_org":
                    r = _cn_org_clean(text, m)
                    if not r:
                        continue
                    s, e = r
                elif callable(check):
                    if not check(m.group(0)):
                        continue
                    src = "checksum"
                if t == "ORG" and any(text[s:e] == p or text[s:e].startswith(p + " ") for p in PUBLIC_ORGS):
                    continue
                found.append(Span(s, e, t, text[s:e], src))
        spans = _resolve(found)
        return _resolve(spans + _ids_next_to_people(text, spans))


# 紧挨着人名的编号：Tina (E20817)、韩雨桐 E20931 供应链、Zhang Wei | E-20417 | RMB
_ADJ_ID = re.compile(r"[\s(（,，|:：/]{1,4}([A-Z]{1,4}-?\d{4,10}|\d{5,8})(?![A-Za-z0-9\-])")
_ADJ_ID_BEFORE = re.compile(r"(?<![A-Za-z0-9\-])([A-Z]{1,4}-?\d{4,10})[\s|,，:：]{1,3}$")
_PERSONISH = {"PERSON", "CUSTOMER", "PATIENT", "EMPLOYEE", "CANDIDATE", "CLIENT"}


def _ids_next_to_people(text: str, spans: List[Span]) -> List[Span]:
    out: List[Span] = []
    for sp in spans:
        if sp.type not in _PERSONISH:
            continue
        m = _ADJ_ID.match(text, sp.end)
        if m and not re.fullmatch(r"(?:19|20)\d\d\d{0,4}", m.group(1)):  # 年份、日期不算
            out.append(Span(m.start(1), m.end(1), "ID_NO", m.group(1), "rule"))
        m = _ADJ_ID_BEFORE.search(text[max(0, sp.start - 16):sp.start])
        if m:
            off = max(0, sp.start - 16)
            out.append(Span(off + m.start(1), off + m.end(1), "ID_NO", m.group(1), "rule"))
    return out


_PRIORITY = {"dict": 0, "checksum": 1, "rule": 2, "model": 3}


def is_public_org(value: str) -> bool:
    return any(value == p or value.startswith(p + " ") or value.endswith(p) for p in PUBLIC_ORGS)


def _resolve(spans: List[Span]) -> List[Span]:
    """重叠时：字典 > 校验 > 规则；同级取更长的。"""
    import bisect

    spans.sort(key=lambda x: (_PRIORITY[x.source], -(x.end - x.start), x.start))
    starts: List[int] = []  # 已选区间按起点排序（互不重叠，所以终点也有序）
    chosen: List[Span] = []
    for sp in spans:
        i = bisect.bisect_left(starts, sp.start)
        if i > 0 and chosen[i - 1].end > sp.start:
            continue
        if i < len(chosen) and chosen[i].start < sp.end:
            continue
        starts.insert(i, sp.start)
        chosen.insert(i, sp)
    return chosen
