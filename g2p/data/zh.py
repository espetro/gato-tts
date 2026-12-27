"""Writes packs/zh/lexicon.tsv: words with a price (from their frequency) and a reading in pinyin with tone digits.

python3 data/zh.py <dir with jieba.txt phrase.txt kMandarin_8105.txt kMandarin.txt> [least frequency]

A reading is composed from the longest known phrases and else from single characters. 一 and 不 keep a letter of their
own, because their tone depends on the next syllable; {yi} and {bu} in the rules. A final r on a syllable is erhua.
"""
import math, re, sys, unicodedata
from pathlib import Path

src, least = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 30
here = Path(__file__).resolve().parent.parent / "packs/zh"
TONES = {"\u0304": "1", "\u0301": "2", "\u030c": "3", "\u0300": "4"}


def plain(p):
    """lǜ is lv4."""
    tone, out = "5", ""
    for c in unicodedata.normalize("NFD", p.strip().lower()):
        if c in TONES:
            tone = TONES[c]
        elif c == "\u0308":
            out = out[:-1] + "v"
        elif c.isalpha():
            out += "g" if c == "ɡ" else c
    return out + tone


# Single characters: the common reading where the table names a rarer one, by our own judgement.
SINGLE = dict(x.split(":") for x in """
长:chang2 行:xing2 只:zhi3 为:wei4 得:de5 地:de5 着:zhe5 了:le5 的:de5 还:hai2 都:dou1 们:men5 子:zi3 儿:er2 么:me5 吗:ma5 呢:ne5
吧:ba5 啊:a5 呀:ya5 哇:wa5 嘛:ma5 啦:la5 喽:lou5 过:guo4 重:zhong4 种:zhong3 分:fen1 好:hao3 没:mei2 教:jiao1 背:bei4 倒:dao4 转:zhuan3
空:kong1 当:dang1 发:fa1 应:ying1 中:zhong1 相:xiang1 朝:chao2 曾:ceng2 便:bian4 传:chuan2 藏:cang2 弹:dan4 调:diao4 干:gan4 角:jiao3
觉:jue2 落:luo4 率:lv4 量:liang4 难:nan2 切:qie1 散:san4 似:si4 系:xi4 血:xue4 要:yao4 与:yu3 载:zai4 正:zheng4 作:zuo4 和:he2 会:hui4
大:da4 数:shu4 更:geng4 少:shao3 处:chu4 间:jian1 将:jiang1 看:kan4 乐:le4 累:lei4 露:lu4 模:mo2 宁:ning2 强:qiang2 圈:quan1 塞:sai1
省:sheng3 盛:sheng4 石:shi2 说:shuo1 提:ti2 吐:tu3 鲜:xian1 降:jiang4 解:jie3 尽:jin4 禁:jin4 据:ju4 卷:juan3 卡:ka3 给:gei3 供:gong1
冠:guan4 号:hao4 喝:he1 横:heng2 划:hua4 混:hun4 几:ji3 济:ji4 假:jia3 差:cha4 称:cheng1 冲:chong1 单:dan1 担:dan1 度:du4 恶:e4 佛:fo2
夫:fu1 服:fu2 盖:gai4 杆:gan1 个:ge4 冒:mao4 埋:mai2 片:pian4 漂:piao1 铺:pu1 奇:qi2 亲:qin1 曲:qu3 任:ren4 色:se4 谁:shei2 什:shen2
宿:su4 挑:tiao1 帖:tie1 通:tong1 兴:xing4 旋:xuan2 压:ya1 咽:yan4 仔:zai3 炸:zha4 折:zhe2 挣:zheng4 只有:zhi3you3 扎:zha1 占:zhan4 钉:ding1
那:na4 哪:na3 这:zhe4 一:一 不:不 〇:ling2 嗯:en4 哦:o4 哎:ai1 喂:wei4 噢:o1 呗:bei5 咯:lo5 吓:xia4 否:fou3 别:bie2 参:can1 奔:ben1
""".split())
# Words whose last syllable has no tone, and common words that the tables miss or give a rarer reading.
LIGHT = """爸爸 妈妈 哥哥 姐姐 弟弟 妹妹 爷爷 奶奶 叔叔 舅舅 姑姑 宝宝 太太 娃娃 星星 猩猩 朋友 先生 学生 东西 时候 地方 事情 意思 知道 认识
漂亮 明白 清楚 告诉 喜欢 觉得 休息 衣服 眼睛 耳朵 头发 嘴巴 鼻子 肚子 脑袋 胳膊 指甲 尾巴 窗户 关系 消息 客气 便宜 舒服 麻烦 故事 本事 照顾
聪明 糊涂 厉害 热闹 暖和 凉快 新鲜 结实 干净 整齐 老实 精神 月亮 太阳 云彩 石头 木头 骨头 舌头 馒头 枕头 拳头 罐头 前头 后头 里头 外头 上头 下头 丫头 念头
包子 我们 你们 他们 她们 它们 咱们 人们 孩子们 朋友们 什么 怎么 那么 这么 多么 要么 为了 除了 算了 极了 好了 对了 罢了 晚上 早上 桌上 路上 身上 地上 世界上
家里 这里 那里 哪里 心里 夜里 手里 眼里 屋里 城里 水里 嘴里 葡萄 玻璃 萝卜 豆腐 点心 粮食 庄稼 蘑菇 核桃 石榴 苍蝇 蚂蚁 狐狸 骆驼 刺猬 蛤蟆 牲口 畜生 师傅 大夫 护士 裁缝 和尚
媳妇 姑娘 小伙子 闺女 亲戚 邻居 街坊 部分 名字 生意 买卖 钥匙 扫帚 抽屉 灯笼 风筝 笤帚 算盘 行李 包袱 被子 褥子 功夫 工夫 力气 脾气 福气 运气 秀才 状元 笑话 打扮 打听 打算 打量 收拾
商量 答应 应付 吩咐 嘱咐 招呼 称呼 帮忙 耽误 折腾 琢磨 咳嗽 哆嗦 唠叨 嘟囔 溜达 逛逛 看看 想想 说说 试试 听听 走走 等等 谢谢 对付 将就 见识 委屈 稀罕 体面 牢靠 利索 啰嗦 马虎 含糊 迷糊 模糊 规矩 动静 合同 忘了 觉得 记得 值得 懂得 显得 使得 舍得 免得 晓得 懒得
有的 似的 别的 是的 真的 好的 目的地 有些人 这个 那个 哪个 吃吧 走吧 好吗 对吗 是吗 是吧""".split()
LIGHT = [w for w in LIGHT if w not in {"太阳", "蚂蚁", "目的地", "有些人", "世界上", "邻居", "帮忙", "这个", "那个", "哪个", "模糊", "新鲜", "整齐"}]
OWN = dict(x.split(":") for x in """
分子:fen1zi3 不法分子:不fa3fen4zi3 犯罪分子:fan4zui4fen4zi3 第一:di4yi1 十一:shi2yi1 一月:yi1yue4 一号:yi1hao4 一九:yi1jiu3 二一:er4yi1 三一:san1yi1 一二:yi1er4 一一:yi1yi1 一二三:yi1er4san1 统一:tong3yi1 唯一:wei2yi1 之一:zhi1yi1
星期一:xing1qi1yi1 周一:zhou1yi1 礼拜一:li3bai4yi1 万一:wan4yi1 五一:wu3yi1 单一:dan1yi1 一级:yi1ji2 一等奖:yi1deng3jiang3 初一:chu1yi1 高一:gao1yi1 大一:da4yi1 一楼:yi1lou2 一班:yi1ban1
一只:一zhi1 两只:liang3zhi1 三只:san1zhi1 四只:si4zhi1 五只:wu3zhi1 六只:liu4zhi1 几只:ji3zhi1 这只:zhe4zhi1 那只:na4zhi1 每只:mei3zhi1 只手:zhi1shou3
目的:mu4di4 目的地:mu4di4di4 的确:di2que4 的士:di1shi4 土地:tu3di4 地上:di4shang5 地下:di4xia4 大地:da4di4 各地:ge4di4 当地:dang1di4 天地:tian1di4 本地:ben3di4 外地:wai4di4 地:de5 地区:di4qu1 地球:di4qiu2
怎么样:zen3me5yang4 怎么办:zen3me5ban4 为什么:wei4shen2me5 什么:shen2me5 没什么:mei2shen2me5 这么:zhe4me5 那么:na4me5 干什么:gan4shen2me5 多少:duo1shao5 不好意思:不hao3yi4si5 对不起:dui4bu5qi3 了不起:liao3bu5qi3
行不行:xing2bu5xing2 好不好:hao3bu5hao3 是不是:shi4bu5shi4 能不能:neng2bu5neng2 要不要:yao4bu5yao4 会不会:hui4bu5hui4 有没有:you3mei2you3 对不对:dui4bu5dui4 可不可以:ke3bu5ke3yi3 知不知道:zhi1bu5zhi1dao4 差不多:cha4bu5duo1
来不及:lai2bu5ji2 舍不得:she3bu5de5 看不见:kan4bu5jian4 听不懂:ting1bu5dong3 忍不住:ren3bu5zhu4 巴不得:ba1bu5de5 怪不得:guai4bu5de5 看不起:kan4bu5qi3 说不定:shuo1bu5ding4
还是:hai2shi4 还有:hai2you3 还要:hai2yao4 还书:huan2shu1 还给:huan2gei3 归还:gui1huan2 还款:huan2kuan3 还钱:huan2qian2 得到:de2dao4 得了:de2le5 取得:qu3de2 获得:huo4de2 赢得:ying2de2 不得不:不de2不 得去:dei3qu4 我得:wo3dei3 总得:zong3dei3 必得:bi4dei3
会议:hui4yi4 了解:liao3jie3 不了:不liao3 受不了:shou4bu5liao3 为难:wei2nan2 认为:ren4wei2 成为:cheng2wei2 作为:zuo4wei2 称为:cheng1wei2 行为:xing2wei2 以为:yi3wei2 因为:yin1wei4 为主:wei2zhu3 分为:fen1wei2 改为:gai3wei2 列为:lie4wei2 视为:shi4wei2 名为:ming2wei2 均为:jun1wei2 约为:yue1wei2 是为了:shi4wei4le5 为例:wei2li4 为止:wei2zhi3 最为:zui4wei2 极为:ji2wei2 更为:geng4wei2 较为:jiao4wei2 尤为:you2wei2
长大:zhang3da4 校长:xiao4zhang3 市长:shi4zhang3 部长:bu4zhang3 成长:cheng2zhang3 增长:zeng1zhang3 生长:sheng1zhang3 长江:chang2jiang1 长得:zhang3de5 长城:chang2cheng2 重新:chong2xin1 重复:chong2fu4 重庆:chong2qing4 银行:yin2hang2 行业:hang2ye4 一行:一hang2 觉:jiao4 睡觉:shui4jiao4 音乐:yin1yue4 快乐:kuai4le4
东西方:dong1xi1fang1 着急:zhao2ji2 睡着:shui4zhao2 看着:kan4zhe5 接着:jie1zhe5 沿着:yan2zhe5 随着:sui2zhe5 意味着:yi4wei4zhe5 着力:zhuo2li4 着重:zhuo2zhong4 沉着:chen2zhuo2 穿着:chuan1zhe5 朝着:chao2zhe5 朝阳:zhao1yang2 都市:du1shi4 首都:shou3du1 成都:cheng2du1
女儿:nv3er2 儿子:er2zi5 儿童:er2tong2 幼儿:you4er2 婴儿:ying1er2 孤儿:gu1er2 胎儿:tai1er2 男儿:nan2er2 少儿:shao4er2 儿女:er2nv3 儿:er2
一点儿:一dianr3 有点儿:you3dianr3 一会儿:一huir4 哪儿:nar3 这儿:zher4 那儿:nar4 玩儿:wanr2 花儿:huar1 事儿:shir4 味儿:weir4 劲儿:jinr4 活儿:huor2 点儿:dianr3 会儿:huir4 画儿:huar4 今儿:jinr1 明儿:mingr2 小孩儿:xiao3hair2 聊天儿:liao2tianr1 好玩儿:hao3wanr2 一块儿:一kuair4 好好儿:hao3haor1
东西:dong1xi5 地道:di4dao4 大夫:dai4fu5 大人:da4ren5 大学:da4xue2 便宜:pian2yi5 便利:bian4li4 教授:jiao4shou4 教育:jiao4yu4 教师:jiao4shi1 教室:jiao4shi4 教学:jiao4xue2 教练:jiao4lian4 宗教:zong1jiao4 调查:diao4cha2 调整:tiao2zheng3 空调:kong1tiao2 强调:qiang2diao4 协调:xie2tiao2 数据:shu4ju4 数学:shu4xue2
干部:gan4bu4 干净:gan1jing4 干燥:gan1zao4 发现:fa1xian4 头发:tou2fa5 理发:li3fa4 应该:ying1gai1 适应:shi4ying4 反应:fan3ying4 供应:gong1ying4 处理:chu3li3 相处:xiang1chu3 处于:chu3yu2 处分:chu3fen4 部分:bu4fen5 成分:cheng2fen4 充分:chong1fen4 过分:guo4fen4 十分:shi2fen1 当作:dang4zuo4 适当:shi4dang4 恰当:qia4dang4 上当:shang4dang4
觉悟:jue2wu4 倒是:dao4shi4 倒闭:dao3bi4 打倒:da3dao3 摔倒:shuai1dao3 跌倒:die1dao3 转动:zhuan4dong4 空白:kong4bai2 有空:you3kong4 没空:mei2kong4 中奖:zhong4jiang3 相机:xiang4ji1 照相:zhao4xiang4 真相:zhen1xiang4 首相:shou3xiang4 曾经:ceng2jing1 传记:zhuan4ji4 西藏:xi1zang4 宝藏:bao3zang4 主角:zhu3jue2 角色:jue2se4 效率:xiao4lv4 率领:shuai4ling3 测量:ce4liang2 商量:shang1liang5 灾难:zai1nan4 难民:nan4min2 一切:一qie4 亲切:qin1qie4 切实:qie4shi2 密切:mi4qie4 联系:lian2xi4 记载:ji4zai3 下载:xia4zai4 正月:zheng1yue4 爱好:ai4hao4 好奇:hao4qi2 更新:geng1xin1 变更:bian4geng1 少年:shao4nian2 青少年:qing1shao4nian2 中间:zhong1jian1 将军:jiang1jun1 模样:mu2yang4 暴露:bao4lu4 投降:tou2xiang2 尽管:jin3guan3 参加:can1jia1 参差:cen1ci1 差别:cha1bie2 出差:chu1chai1 差异:cha1yi4 称职:chen4zhi2 几乎:ji1hu1 给予:ji3yu3 供给:gong1ji3 号召:hao4zhao4 勉强:mian3qiang3 兴奋:xing1fen4 兴趣:xing4qu4 高兴:gao1xing4 复兴:fu4xing1 新兴:xin1xing1 占领:zhan4ling3 否定:fou3ding4 说服:shuo1fu2 宿舍:su4she4 挑战:tiao3zhan4 挣扎:zheng1zha2 折磨:zhe2mo2 答案:da2an4 答应:da1ying5 结果:jie2guo3 结实:jie1shi5 几个:ji3ge4 看守:kan1shou3 血液:xue4ye4 游说:you2shui4 单位:dan1wei4 单于:chan2yu2 似乎:si4hu1 似的:shi4de5 担心:dan1xin1 负担:fu4dan1 那些:na4xie1 哪些:na3xie1 关系:guan1xi5 炸弹:zha4dan4 弹琴:tan2qin2 弹性:tan2xing4 佛教:fo2jiao4 仿佛:fang3fu2 宁可:ning4ke3 散步:san4bu4 分散:fen1san4 散文:san3wen2 种植:zhong4zhi2 各种:ge4zhong3 埋怨:man2yuan4 漂白:piao3bai2 铺子:pu4zi5 片子:pian1zi5 曲折:qu1zhe2 歌曲:ge1qu3 任务:ren4wu4 旋转:xuan2zhuan3 琢磨:zuo2mo5
""".split())
LATIN = dict(x.split(":") for x in """a:ei1 b:bi4 c:xi1 d:di4 e:yi4 f:ai2fu5 g:ji4 h:ai2chi5 i:ai4 j:zhei4 k:kei4 l:ai2lou5 m:ai2mu5 n:en1 o:ou1 p:pi4 q:kiu1 r:a4 s:ai2si5 t:ti4 u:you1 v:wei1 w:da2bu5liu5 x:ai2ke5si5 y:wai4 z:zei4""".split())

single = {}
for name in ("kMandarin.txt", "kMandarin_8105.txt"):
    for l in open(src / name, encoding="utf8"):
        if m := re.match(r"U\+([0-9A-F]+): ([^\s,]+)", l):
            single[chr(int(m[1], 16))] = plain(m[2])
single.update({k: v for k, v in SINGLE.items() if len(k) == 1})
single["觉"] = "jue2"

phrase = {}
for l in open(src / "phrase.txt", encoding="utf8"):
    l = l.split("#")[0].strip()
    if ": " in l:
        w, p = l.split(": ")
        p = [plain(x) for x in p.split()]
        if len(p) == len(w):
            phrase.setdefault(w, [c if c in "一不" else x for c, x in zip(w, p)])
# The phrases write 儿 without a tone where it only colours the syllable before it.
for w, p in phrase.items():
    for i, c in enumerate(w):
        if i and c == "儿" and p[i] == "er5" and p[i - 1] not in "一不":
            p[i - 1] = p[i - 1][:-1] + "r" + p[i - 1][-1]
            p[i] = ""

YEAR = dict(zip("零一二三四五六七八九", "ling2 yi1 er4 san1 si4 wu3 liu4 qi1 ba1 jiu3".split()))
OWN.update({"一" + c + d: "yi1" + YEAR[c] + YEAR[d] for c in "七八九" for d in YEAR})
own = {k: re.findall(r"[a-z]+\d|一|不", v) for k, v in OWN.items() if len(k) > 1}
jieba = {}
for l in open(src / "jieba.txt", encoding="utf8"):
    w, f, *_ = l.split()
    if re.fullmatch(r"[\u3400-\u9fff〇]+", w):
        jieba[w] = int(f)
# 子 at the end of a word that is no compound with a scholar, seed or particle in it.
FULL_ZI = set("电 原 分 粒 质 中 离 量 光 孔 孟 老 庄 荀 墨 韩 男 女 王 太 天 君 弟 父 母 游 才 士 棋 学 夫 公 赤 骄 浪 臣 种 莲 瓜 精 卵 因 核 微 晶 介 声 强 轻 重 费米".split())


def reading(w):
    """The reading of w as a list of syllables."""
    if w in own:
        return own[w]
    if len(w) > 1 and w in phrase:
        out = [x for x in phrase[w]]
    else:
        # The fewest parts, then the longest first.
        best = [None] * (len(w) + 1)
        best[0] = (0, [])
        for i in range(len(w)):
            if best[i] is None:
                continue
            for j in range(i + 1, min(len(w), i + 8) + 1):
                part = w[i:j]
                if part == w and len(w) > 1:
                    continue
                r = own.get(part) or (phrase.get(part) if j - i > 1 else ([single[part]] if part in single else None))
                if r is None:
                    continue
                if best[j] is None or best[i][0] + 1 < best[j][0]:
                    best[j] = (best[i][0] + 1, best[i][1] + r)
        if best[-1] is None:
            return None
        out = list(best[-1][1])
    if len(w) == len(out) > 1:
        if w[-1] == "子" and out[-1] == "zi3" and w[-2] not in FULL_ZI:
            out[-1] = "zi5"
        if w[-1] == "们":
            out[-1] = "men5"
        if w in light:
            out[-1] = out[-1][:-1] + "5"
        if w[-1] == "地" and out[-1] == "de5" and len(w) == 2:
            out[-1] = "di4"
    return out


light = set(LIGHT)
total = sum(jieba.values())
rows = {}
for c, r in single.items():
    rows[c] = (jieba.get(c, 1), r)
for w, f in jieba.items():
    if len(w) > 1 and (f >= least or (f >= 5 and w in phrase)) and len(w) <= 8 and (r := reading(w)):
        rows[w] = (f, "".join(r))
for w in [*own, *LIGHT]:
    if len(w) > 1:
        rows[w] = (max(jieba.get(w, 0), 300), "".join(reading(w)))
for c, r in LATIN.items():
    rows[c] = (1, r)
rows = {w: x for w, x in rows.items() if "ê" not in x[1]}
with open(here / "lexicon.tsv", "w", encoding="utf8") as out:
    for w in sorted(rows):
        f, r = rows[w]
        r = r.replace("一", "{yi}").replace("不", "{bu}")
        out.write(f"{w}\t{-math.log(max(f, 1) / total):.1f}\t{r}\n")
print(len(rows), "words")
