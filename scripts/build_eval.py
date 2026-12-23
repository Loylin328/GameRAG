"""构建固定评测集：220 条人工标注问答（58 FAQ + 142 RAG + 20 拒答）。"""

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "game_rag", "data", "eval", "eval_set.jsonl")
FAQ_CSV = os.path.join(ROOT, "game_rag", "data", "faq", "game_faq.csv")

FAQ_EXACT = [
    ("genshin", "4.8", "艾梅莉埃带什么圣遗物？"),
    ("genshin", "4.8", "娜维娅的突破材料是什么？"),
    ("genshin", "4.8", "夜兰需要多少充能？"),
    ("genshin", "4.8", "妮露的生命值目标是多少？"),
    ("genshin", "4.8", "4.8活动商店优先兑换什么？"),
    ("genshin", "5.0", "玛拉妮带什么圣遗物？"),
    ("genshin", "5.0", "基尼奇需要多少充能？"),
    ("genshin", "5.0", "祝圣之霜怎么使用？"),
    ("genshin", "5.0", "5.0新周本叫什么？"),
    ("genshin", "5.0", "黑曜秘典四件套效果是什么？"),
    ("genshin", "5.0", "烬城勇者绘卷四件套效果是什么？"),
    ("genshin", "5.0", "5.0天赋书副本哪天开放角逐系列？"),
    ("genshin", "all", "原神每天恢复多少树脂？"),
    ("genshin", "all", "脆弱树脂应该留到什么时候用？"),
    ("starrail", "1.6", "阮·梅需要多少击破特攻？"),
    ("starrail", "1.6", "真理医生带什么遗器？"),
    ("starrail", "1.6", "雪衣怎么获得？"),
    ("starrail", "1.6", "黄金与机械通关难度5有什么奖励？"),
    ("starrail", "2.0", "黑天鹅需要多少效果命中？"),
    ("starrail", "2.0", "花火需要多少速度？"),
    ("starrail", "2.0", "匹诺康尼一共有多少宝箱？"),
    ("starrail", "2.0", "2.0新周本掉落什么材料？"),
    ("starrail", "2.0", "哈努兄弟越狱记活动奖励有哪些？"),
    ("starrail", "all", "星铁击破伤害和什么有关？"),
    ("starrail", "all", "星铁混沌回忆满星要求是什么？"),
    ("wukong", "1.0", "黑熊精推荐多少级挑战？"),
    ("wukong", "1.0", "黄眉的金身怎么破？"),
    ("wukong", "1.0", "毒敌大王怎么触发？"),
    ("wukong", "1.0", "玉观音葫芦可以喝几口？"),
    ("wukong", "1.0", "三冬虫有什么用？"),
    ("wukong", "1.0", "灵光点优先点什么？"),
    ("wukong", "1.0", "聚形散气有什么效果？"),
    ("wukong", "1.0", "二周目会继承什么？"),
    ("wukong", "1.0", "定身术冷却时间和持续时间是多少？"),
    ("all", "all", "客服电话是多少？"),
]

FAQ_PARAPHRASE = [
    ("genshin", "4.8", "艾梅莉埃毕业圣遗物选哪套？"),
    ("genshin", "4.8", "娜维娅突破都要哪些材料？"),
    ("genshin", "4.8", "夜兰充能要求是多少？"),
    ("genshin", "4.8", "妮露血量要堆到多少？"),
    ("genshin", "5.0", "玛拉妮圣遗物怎么配？"),
    ("genshin", "5.0", "基尼奇充能要多少？"),
    ("genshin", "5.0", "祝圣之霜的使用方法是什么？"),
    ("genshin", "5.0", "5.0的新周本是哪个？"),
    ("genshin", "5.0", "黑曜秘典四件套有什么用？"),
    ("genshin", "all", "原神一天能恢复多少树脂？"),
    ("genshin", "all", "脆弱树脂什么时候用比较好？"),
    ("starrail", "1.6", "阮梅击破特攻堆到多少？"),
    ("starrail", "1.6", "真理医生遗器怎么选？"),
    ("starrail", "1.6", "黄金与机械难度5奖励是什么？"),
    ("starrail", "2.0", "黑天鹅效果命中要多少？"),
    ("starrail", "2.0", "花火速度要求多少？"),
    ("starrail", "2.0", "匹诺康尼宝箱一共几个？"),
    ("starrail", "2.0", "2.0周本掉什么材料？"),
    ("starrail", "all", "击破伤害受哪些因素影响？"),
    ("starrail", "all", "混沌回忆满星有什么要求？"),
    ("wukong", "1.0", "打黑熊精需要多少级？"),
    ("wukong", "1.0", "黄眉金身怎么破除？"),
    ("wukong", "1.0", "毒敌大王怎么解锁？"),
    ("wukong", "1.0", "玉观音葫芦能喝几次？"),
    ("wukong", "1.0", "三冬虫有什么用途？"),
    ("wukong", "1.0", "灵光点先加什么？"),
]

# (game_id, version, query, gold_doc_id, evidence)
RAG = [
    # genshin 4.8 build
    ("genshin", "4.8", "4.8上半卡池的两位五星角色是谁？", "genshin_4.8_build", "上半艾梅莉埃与夜兰"),
    ("genshin", "4.8", "4.8版本每天自然恢复多少原粹树脂？", "genshin_4.8_build", "每天自然恢复 180 点原粹树脂"),
    ("genshin", "4.8", "艾梅莉埃突破用的苦离果在哪里采？", "genshin_4.8_build", "采集点在枫丹柔灯港西北侧的山坡"),
    ("genshin", "4.8", "艾梅莉埃的专武和四星替代分别是什么？", "genshin_4.8_build", "武器首选专武「柔灯挽歌」，四星替代是「决斗之枪」和「匣里灭辰」"),
    ("genshin", "4.8", "娜维娅的裂晶弹片最多能存几枚？", "genshin_4.8_build", "最多储存 6 枚"),
    ("genshin", "4.8", "娜维娅毕业攻击力和暴击率要多少？", "genshin_4.8_build", "暴击率建议堆到 75% 以上，攻击力达到 2800"),
    ("genshin", "4.8", "夜兰的武器怎么选？", "genshin_4.8_build", "武器首选「若水」，四星替代为「西风猎弓」或「祭礼弓」"),
    ("genshin", "4.8", "妮露绽放队为什么不能带风岩角色？", "genshin_4.8_build", "妮露队伍中只能放入水元素和草元素角色，否则天赋无法触发"),
    ("genshin", "4.8", "45级之前要不要用脆弱树脂刷圣遗物？", "genshin_4.8_build", "45 级之前不建议使用脆弱树脂刷金色圣遗物"),
    ("genshin", "4.8", "艾梅莉埃需要刻意堆元素精通吗？", "genshin_4.8_build", "艾梅莉埃不需要刻意堆叠元素精通"),
    # genshin 4.8 combat
    ("genshin", "4.8", "水系角色打蒸发是多少倍率？", "genshin_4.8_combat", "水元素触发蒸发伤害倍率为 2.0 倍"),
    ("genshin", "4.8", "扩散反应能降低多少抗性？", "genshin_4.8_combat", "降低敌人对应元素抗性 40%，持续 10 秒"),
    ("genshin", "4.8", "燃烧反应持续几秒？", "genshin_4.8_combat", "每秒造成一次火元素伤害，持续 4 秒"),
    ("genshin", "4.8", "4.8推荐燃烧队带哪四个角色？", "genshin_4.8_combat", "艾梅莉埃、托马、班尼特和万叶"),
    ("genshin", "4.8", "艾梅莉埃元素爆发持续和冷却时间是多少？", "genshin_4.8_combat", "元素爆发持续 10 秒，冷却 15 秒"),
    ("genshin", "4.8", "胡桃蒸发队的输出顺序是什么？", "genshin_4.8_combat", "钟离长按元素战技套盾，行秋元素爆发接元素战技，夜兰元素爆发接元素战技，胡桃元素战技后连续重击"),
    ("genshin", "4.8", "永冻队不适合打什么类型的敌人？", "genshin_4.8_combat", "永冻队对不能冻结的首领无效"),
    ("genshin", "4.8", "双岩共鸣能提供什么加成？", "genshin_4.8_combat", "双岩共鸣提供 15% 护盾强效和护盾下 15% 增伤"),
    ("genshin", "4.8", "4.8深渊12层上下半各给多少时间？", "genshin_4.8_combat", "上半 90 秒、下半 90 秒"),
    ("genshin", "4.8", "万叶长按元素战技冷却延长到几秒？", "genshin_4.8_combat", "冷却延长到 9 秒"),
    # genshin 4.8 explore
    ("genshin", "4.8", "4.8主题活动每天最多拿多少欢夏礼券？", "genshin_4.8_explore", "每日通过小游戏和剧情任务最多获得 1200 张"),
    ("genshin", "4.8", "欢夏礼券商店搬空总共要多少张？", "genshin_4.8_explore", "活动商店总需求为 12000 张"),
    ("genshin", "4.8", "希穆兰卡包含哪三个区域？", "genshin_4.8_explore", "「星轨王城」「赐福森林」「积木矿窟」三个区域"),
    ("genshin", "4.8", "星轨王城的纸蛙解谜怎么完成？", "genshin_4.8_explore", "按顺序踩下三块发光的积木即可"),
    ("genshin", "4.8", "苦离果全图一共有多少个点位？", "genshin_4.8_explore", "全图共 74 个点位"),
    ("genshin", "4.8", "初露之源从哪个传送点下水采集？", "genshin_4.8_explore", "建议从「希望之路」传送点下水"),
    ("genshin", "4.8", "枫丹声望达到8级有什么奖励？", "genshin_4.8_explore", "枫丹声望等级达到 8 级可以领取「柔灯挽歌」的武器图纸和全新的晶蝶诱捕装置"),
    ("genshin", "4.8", "4.8版本更新维护补偿多少原石？", "genshin_4.8_explore", "版本更新的维护补偿为 300 原石"),
    ("genshin", "4.8", "没用完的欢夏礼券会怎么处理？", "genshin_4.8_explore", "按 1 比 10 转换为摩拉"),
    ("genshin", "4.8", "裁断的突破材料幽邃刻像由什么掉落？", "genshin_4.8_explore", "由枫丹发条机关掉落"),
    # genshin 5.0 build
    ("genshin", "5.0", "5.0角色夜魂加持消耗什么资源维持？", "genshin_5.0_build", "并可以消耗「燃素」长时间维持"),
    ("genshin", "5.0", "祝圣之霜几个能指定一次主词条？", "genshin_5.0_build", "每消耗 4 个祝圣之霜可以指定一次圣遗物主词条"),
    ("genshin", "5.0", "玛拉妮突破用的浪沫羽鳃有多少采集点？", "genshin_5.0_build", "每 48 小时刷新 68 个点位"),
    ("genshin", "5.0", "玛拉妮毕业生命值和暴击伤害目标是多少？", "genshin_5.0_build", "生命值 42000、暴击率 60%、暴击伤害 180%"),
    ("genshin", "5.0", "玛拉妮的四星武器替代有哪些？", "genshin_5.0_build", "四星替代是「遗祀玉珑」和「流浪乐章」"),
    ("genshin", "5.0", "基尼奇突破材料肉龙掌在哪采？", "genshin_5.0_build", "分布在悬木人区域的悬崖边，共 72 个点位"),
    ("genshin", "5.0", "基尼奇的天赋增伤靠谁触发？", "genshin_5.0_build", "艾梅莉埃的燃烧伤害可以稳定触发基尼奇的天赋增伤"),
    ("genshin", "5.0", "黑曜秘典适合哪些角色使用？", "genshin_5.0_build", "该套装只对能够进入夜魂加持的角色生效，玛拉妮和基尼奇是主要使用者"),
    ("genshin", "5.0", "5.0合成台能合成哪些圣遗物？", "genshin_5.0_build", "可以合成「回声之林夜话」和「未竟的遐思」"),
    ("genshin", "5.0", "纪行50级给的祝圣之霜应该怎么用？", "genshin_5.0_build", "纪行达到 50 级后获得的祝圣之霜不要急着使用，等确定主输出角色后再指定主词条"),
    # genshin 5.0 combat
    ("genshin", "5.0", "战斗里纳塔角色消耗的是燃素吗？", "genshin_5.0_combat", "战斗中纳塔角色不直接消耗燃素，而是消耗夜魂值"),
    ("genshin", "5.0", "夜魂伤害破燃素护盾的效率是普通的几倍？", "genshin_5.0_combat", "效率是普通伤害的两倍"),
    ("genshin", "5.0", "玛拉妮夜魂加持下最多冲撞几次？", "genshin_5.0_combat", "夜魂加持状态下最多冲撞 3 次"),
    ("genshin", "5.0", "玛拉妮队伍里香菱需要多少充能？", "genshin_5.0_combat", "需要 220% 元素充能效率才能稳定循环"),
    ("genshin", "5.0", "基尼奇夜魂值上限和每次旋转消耗是多少？", "genshin_5.0_combat", "夜魂值上限为 80 点，每次旋转消耗 10 点"),
    ("genshin", "5.0", "基尼奇燃烧队的标准四人是谁？", "genshin_5.0_combat", "基尼奇、艾梅莉埃、托马和班尼特"),
    ("genshin", "5.0", "5.0深渊祝福最多叠加几层？", "genshin_5.0_combat", "角色触发夜魂相关反应时，队伍全员获得 15% 伤害加成，持续 8 秒，最多叠加 2 层"),
    ("genshin", "5.0", "5.0深渊下半首领的弱点是什么元素？", "genshin_5.0_combat", "弱点是草元素和火元素"),
    ("genshin", "5.0", "艾梅莉埃燃烧队在5.0伤害提升了多少？", "genshin_5.0_combat", "燃烧队的整体伤害比 4.8 提升了约 15%"),
    ("genshin", "5.0", "5.0托马和班尼特各需要多少充能？", "genshin_5.0_combat", "托马需要 200% 充能，班尼特需要 220% 充能"),
    # genshin 5.0 explore
    ("genshin", "5.0", "纳塔巡礼每天最多能获得多少荣光徽记？", "genshin_5.0_explore", "每日通过三个小游戏最多获取 1400 枚"),
    ("genshin", "5.0", "纳塔巡礼商店有哪些重要奖励？", "genshin_5.0_explore", "1000 原石、智识之冕 1 个、大英雄的经验 25 本和摩拉 50 万"),
    ("genshin", "5.0", "部族试炼全部通关额外奖励什么？", "genshin_5.0_explore", "全部通关额外获得 1 个智识之冕"),
    ("genshin", "5.0", "万火之瓯有多少个宝箱和火神瞳？", "genshin_5.0_explore", "共有 24 个宝箱和 6 个火神瞳"),
    ("genshin", "5.0", "燧石之火在5.0最高能升到几级？", "genshin_5.0_explore", "5.0 版本最高可以升到 10 级"),
    ("genshin", "5.0", "肉龙掌生长在悬木人的什么位置？", "genshin_5.0_explore", "生长在悬木人区域的悬崖边缘，共 72 个点位"),
    ("genshin", "5.0", "虹彩晶石由什么怪物掉落？", "genshin_5.0_explore", "由纳塔地区的精英怪「熔岩游像」掉落"),
    ("genshin", "5.0", "5.0新周本深邃拟态在哪里？", "genshin_5.0_explore", "新增周本「深邃拟态」位于流泉之众东侧"),
    ("genshin", "5.0", "部族声望4级解锁什么奖励？", "genshin_5.0_explore", "4 级解锁新的风之翼外观"),
    ("genshin", "5.0", "纳塔探索度达到100%奖励什么？", "genshin_5.0_explore", "可以领取 300 原石、2 个「相遇之缘」和 1 个「祝圣之霜」"),
    # starrail 1.6 build
    ("starrail", "1.6", "1.6上半卡池有哪两位五星角色？", "starrail_1.6_build", "上半卡池为阮·梅与刃"),
    ("starrail", "1.6", "阮·梅天赋增伤怎么计算上限？", "starrail_1.6_build", "每 10% 击破特攻提供 0.6% 全队增伤，击破特攻达到 180% 时吃满 36% 增伤上限"),
    ("starrail", "1.6", "阮·梅的专武叫什么名字？", "starrail_1.6_build", "光锥首选专武「镜中故我」"),
    ("starrail", "1.6", "阮·梅推荐的速度和生命值面板是多少？", "starrail_1.6_build", "击破特攻 180%、速度 134、生命值 5000 以上"),
    ("starrail", "1.6", "真理医生需要几个负面效果吃满追加攻击？", "starrail_1.6_build", "负面效果数量达到 3 个时追加攻击倍率提升"),
    ("starrail", "1.6", "真理医生的毕业光锥和四星替代是什么？", "starrail_1.6_build", "光锥首选专武「纯粹思维的洗礼」，四星替代为「论剑」和「星海巡航」"),
    ("starrail", "1.6", "真理医生毕业攻击力和双暴要求多少？", "starrail_1.6_build", "攻击力 3200、暴击率 70%、暴击伤害 180%、速度 110"),
    ("starrail", "1.6", "雪衣的核心伤害机制是什么？", "starrail_1.6_build", "雪衣的核心机制是削减敌人韧性，削韧值越高造成的量子伤害越高"),
    ("starrail", "1.6", "停云终结技能给队友提供什么增益？", "starrail_1.6_build", "终结技可以为队友恢复 50 点能量并提高 50% 攻击力"),
    # starrail 1.6 combat
    ("starrail", "1.6", "量子属性击破会附加什么状态？", "starrail_1.6_combat", "量子属性击破会附加「纠缠」状态"),
    ("starrail", "1.6", "虚数属性击破的禁锢降低多少速度？", "starrail_1.6_combat", "附加「禁锢」，降低敌人速度 30%"),
    ("starrail", "1.6", "阮·梅结界提供多少击破特攻和抗性穿透？", "starrail_1.6_combat", "全队击破特攻提高 50%，并使敌人全属性抗性降低 25%"),
    ("starrail", "1.6", "1.6推荐击破队四名角色是谁？", "starrail_1.6_combat", "雪衣、阮·梅、同谐开拓者、罗刹"),
    ("starrail", "1.6", "托帕的负债证明有什么增伤效果？", "starrail_1.6_combat", "使敌人受到的追加攻击伤害提高 50%"),
    ("starrail", "1.6", "佩拉终结技能降低敌人多少防御？", "starrail_1.6_combat", "佩拉的终结技可以降低敌人 40% 防御"),
    ("starrail", "1.6", "卡芙卡1.6推荐速度和攻击力是多少？", "starrail_1.6_combat", "卡芙卡的速度建议达到 160，攻击力 3500"),
    ("starrail", "1.6", "1.6混沌回忆记忆紊流效果是什么？", "starrail_1.6_combat", "角色击破敌人弱点后，全队速度提高 10%，持续 2 回合，最多叠加 2 层"),
    ("starrail", "1.6", "1.6混沌回忆满星总回合限制是多少？", "starrail_1.6_combat", "每层在 20 个回合内完成，总回合数不超过 30"),
    # starrail 1.6 event
    ("starrail", "1.6", "黄金与机械一共有几个骰子？", "starrail_1.6_event", "该玩法共有 12 个自定义骰子，每个骰子拥有 6 个骰面"),
    ("starrail", "1.6", "黄金与机械难度5给几个自塑尘脂？", "starrail_1.6_event", "包括 2 个「自塑尘脂」、1200 星琼和 1 个「命运的足迹」"),
    ("starrail", "1.6", "扰动等级每提高一级敌人属性提升多少？", "starrail_1.6_event", "每提高 1 级敌人属性提升 8%"),
    ("starrail", "1.6", "异宠拾遗共有多少种造物？", "starrail_1.6_event", "共有 24 种造物"),
    ("starrail", "1.6", "禁闭舱段有多少个宝箱和次元扑满？", "starrail_1.6_event", "禁闭舱段共有 18 个宝箱和 4 个次元扑满"),
    ("starrail", "1.6", "1.6后备开拓力最多能储存多少？", "starrail_1.6_event", "最多储存 2400 点"),
    ("starrail", "1.6", "1.6版本预计能获得多少星琼？", "starrail_1.6_event", "1.6 版本的星琼收入预计为 12000 到 14000 星琼"),
    ("starrail", "1.6", "模拟宇宙的沉浸器上限是几个？", "starrail_1.6_event", "模拟宇宙的「沉浸器」上限为 8 个"),
    ("starrail", "1.6", "历战余响每周可以挑战几次？", "starrail_1.6_event", "历战余响每周可以挑战三次"),
    # starrail 2.0 build
    ("starrail", "2.0", "黑天鹅的奥迹最多叠加多少层？", "starrail_2.0_build", "最多叠加 50 层"),
    ("starrail", "2.0", "黑天鹅奥迹每层使伤害提高多少？", "starrail_2.0_build", "每层使伤害提高 12%"),
    ("starrail", "2.0", "黑天鹅专武和四星替代分别是什么？", "starrail_2.0_build", "光锥首选专武「重塑时光之忆」，四星替代为「猎物视线」和「晚安与睡颜」"),
    ("starrail", "2.0", "黑天鹅毕业攻击力和速度目标是多少？", "starrail_2.0_build", "效果命中 120%、攻击力 3200、速度 134"),
    ("starrail", "2.0", "花火暴击伤害按多少比例转化为队友暴伤？", "starrail_2.0_build", "花火的暴击伤害会按 24% 的比例转化为队友的暴击伤害加成"),
    ("starrail", "2.0", "花火终结技能恢复几个战技点？", "starrail_2.0_build", "花火的终结技可以恢复 4 个战技点，并使我方全体造成的伤害提高 30%"),
    ("starrail", "2.0", "花火毕业双暴和速度面板是多少？", "starrail_2.0_build", "暴击伤害 200%、速度 160、生命值 6000"),
    ("starrail", "2.0", "米沙终结技最高倍率需要几个战技点？", "starrail_2.0_build", "米沙的终结技需要消耗 2 个战技点才能打出最高倍率"),
    ("starrail", "2.0", "饮月复刻的光锥首选是什么？", "starrail_2.0_build", "光锥首选「比阳光更明亮的」"),
    # starrail 2.0 combat
    ("starrail", "2.0", "黑天鹅奥迹每回合减少几层？", "starrail_2.0_combat", "每回合减少 3 层"),
    ("starrail", "2.0", "死水深潜的先驱四件套怎么触发？", "starrail_2.0_combat", "黑天鹅的「死水深潜的先驱」四件套需要 3 个及以上负面效果才能触发 24% 暴击伤害加成"),
    ("starrail", "2.0", "2.0持续伤害队的标准四人是谁？", "starrail_2.0_combat", "黑天鹅、卡芙卡、阮·梅和罗刹"),
    ("starrail", "2.0", "黑天鹅终结技建议在几层奥迹时释放？", "starrail_2.0_combat", "建议在奥迹叠到 20 层以上时释放"),
    ("starrail", "2.0", "2.0饮月直伤队的阵容是什么？", "starrail_2.0_combat", "丹恒·饮月、花火、停云和罗刹"),
    ("starrail", "2.0", "2.0真理医生换新遗器后伤害提升多少？", "starrail_2.0_combat", "对单伤害提升约 12%"),
    ("starrail", "2.0", "梦境护盾存在时敌人减伤多少？", "starrail_2.0_combat", "护盾存在时受到的伤害降低 50%"),
    ("starrail", "2.0", "2.0混沌回忆的记忆紊流效果是什么？", "starrail_2.0_combat", "持续伤害与追加攻击伤害提高 30%"),
    ("starrail", "2.0", "持续伤害队里卡芙卡和黑天鹅的速度谁更快？", "starrail_2.0_combat", "卡芙卡的速度要高于黑天鹅"),
    # starrail 2.0 event
    ("starrail", "2.0", "哈努兄弟越狱记每天最多获得多少梦境筹码？", "starrail_2.0_event", "每日最多获得 1500 枚"),
    ("starrail", "2.0", "钟表把戏需要调整多少个NPC？", "starrail_2.0_event", "寻找 12 个可调整情绪的 NPC"),
    ("starrail", "2.0", "梦境迷钟共有多少个解谜关卡？", "starrail_2.0_event", "共有 18 个解谜关卡"),
    ("starrail", "2.0", "匹诺康尼四个区域共有多少宝箱和折纸小鸟？", "starrail_2.0_event", "全地图共有 155 个宝箱和 60 只折纸小鸟"),
    ("starrail", "2.0", "折纸小鸟收集完的最终奖励是什么？", "starrail_2.0_event", "最终奖励为 1 个「命运的足迹」和限定头像"),
    ("starrail", "2.0", "美梦脆筒每天能买几个？", "starrail_2.0_event", "每天可以在黄金的时刻购买 3 个"),
    ("starrail", "2.0", "2.0周本前三次挑战消耗多少开拓力？", "starrail_2.0_event", "每周前三次挑战消耗 30 点开拓力"),
    ("starrail", "2.0", "2.0版本星琼预计总收入是多少？", "starrail_2.0_event", "2.0 版本的星琼总收入预计为 15000 到 17000 星琼"),
    ("starrail", "2.0", "模拟宇宙积分每周几重置？", "starrail_2.0_event", "每周一凌晨 4 点重置"),
    # wukong boss
    ("wukong", "1.0", "黑风山首领的挑战顺序是什么？", "wukong_1.0_boss", "牯护院、幽魂、广智、广谋、黑风大王、黑熊精"),
    ("wukong", "1.0", "黑熊精一阶段的输出窗口在什么时候？", "wukong_1.0_boss", "挥爪第三下后会有约 2 秒硬直"),
    ("wukong", "1.0", "黄风大圣推荐多少级挑战？", "wukong_1.0_boss", "黄风大圣是第二章最终首领，推荐角色等级 25 以上"),
    ("wukong", "1.0", "黄风大圣三阶段分身怎么找本体？", "wukong_1.0_boss", "只有本体可以被定身术定住"),
    ("wukong", "1.0", "亢金龙的弱点在哪里？", "wukong_1.0_boss", "头部是亢金龙的弱点"),
    ("wukong", "1.0", "黄眉是第三章首领吗，推荐多少级？", "wukong_1.0_boss", "黄眉是第三章最终首领，推荐角色等级 38 以上"),
    ("wukong", "1.0", "毒敌大王毒伤每层每秒损失多少生命？", "wukong_1.0_boss", "每秒损失 2% 最大生命值"),
    ("wukong", "1.0", "毒敌大王的弱点部位是什么？", "wukong_1.0_boss", "弱点是尾部的毒囊"),
    ("wukong", "1.0", "首领战连续失败三次该怎么办？", "wukong_1.0_boss", "连续失败三次，建议先回到土地庙购买「铁中血」强化武器"),
    ("wukong", "1.0", "击败黑熊精掉落什么？", "wukong_1.0_boss", "击败黑熊精可以获得「黑熊精的精魄」和「避火罩」"),
    ("wukong", "1.0", "毒敌大王的精魄效果是什么？", "wukong_1.0_boss", "使用后可以召唤毒敌大王协助战斗 20 秒，并附加毒属性伤害"),
    # wukong build
    ("wukong", "1.0", "劈棍重击的伤害倍率是多少？", "wukong_1.0_build", "伤害倍率为普通轻棍的 6 倍"),
    ("wukong", "1.0", "立棍期间有什么效果和代价？", "wukong_1.0_build", "立棍期间免疫地面伤害，但会持续消耗气力"),
    ("wukong", "1.0", "戳棍可以向前突进多少米？", "wukong_1.0_build", "向前突进约 8 米的攻击"),
    ("wukong", "1.0", "定身术对首领的有效时间有多久？", "wukong_1.0_build", "对首领的有效时间减半为 3 秒"),
    ("wukong", "1.0", "身外身法消耗什么并制造几个分身？", "wukong_1.0_build", "消耗所有棍势，制造 3 个分身协助战斗"),
    ("wukong", "1.0", "禁字法的增伤和限制分别是什么？", "wukong_1.0_build", "使用后 20 秒内无法使用其他法术，但普通攻击和棍法伤害提高 40%"),
    ("wukong", "1.0", "变身持续多久、冷却多久？", "wukong_1.0_build", "持续 30 秒，冷却 120 秒"),
    ("wukong", "1.0", "初始葫芦可以喝几口，每口回多少血？", "wukong_1.0_build", "初始葫芦可以喝 3 口，每口恢复 35% 最大生命值"),
    ("wukong", "1.0", "大力套四件套的效果是什么？", "wukong_1.0_build", "四件套提供 30% 防御力并让铜头铁臂反击伤害翻倍"),
    # wukong collect
    ("wukong", "1.0", "前三章各有几个土地庙？", "wukong_1.0_collect", "第一章黑风山有 5 个土地庙，第二章黄风岭有 7 个，第三章小西天有 9 个"),
    ("wukong", "1.0", "黑风山隐藏区域钟楼怎么进入？", "wukong_1.0_collect", "可以通过敲钟三次进入隐藏区域「钟楼」"),
    ("wukong", "1.0", "九转还魂丹每周目固定获得几个？", "wukong_1.0_collect", "每周目固定获得 3 个"),
    ("wukong", "1.0", "广智的试炼怎么触发？", "wukong_1.0_collect", "在广智战斗前先去观音禅院敲钟三次"),
    ("wukong", "1.0", "浮屠塔击败四天王幻影获得什么？", "wukong_1.0_collect", "击败四天王幻影后可以获得「禁字法」"),
    ("wukong", "1.0", "全游戏一共有多少个精魄可以装备？", "wukong_1.0_collect", "全游戏共有 12 个精魄可以装备"),
    ("wukong", "1.0", "二周目敌人等级提高多少？", "wukong_1.0_collect", "二周目的敌人等级提高 30%"),
    ("wukong", "1.0", "触发真结局需要满足什么条件？", "wukong_1.0_collect", "需要完成所有隐藏支线并击败隐藏首领"),
]

# (game_id, version, query)
UNANSWERABLE = [
    ("genshin", "4.8", "4.8版本怎么获得火神瞳？"),
    ("genshin", "4.8", "4.8版本玛拉妮怎么冲浪？"),
    ("genshin", "4.8", "4.8版本黑熊精怎么打？"),
    ("genshin", "4.8", "4.8版本纳塔部族声望怎么提升？"),
    ("genshin", "5.0", "5.0版本苦离果在哪里采集？"),
    ("genshin", "5.0", "5.0版本艾梅莉埃的专武是什么？"),
    ("genshin", "5.0", "5.0版本胡桃蒸发队怎么配队？"),
    ("genshin", "5.0", "5.0版本娜维娅带哪套新圣遗物？"),
    ("genshin", "5.0", "原神6.0版本什么时候更新？"),
    ("starrail", "1.6", "1.6版本黑天鹅的奥迹怎么叠加？"),
    ("starrail", "1.6", "1.6版本花火需要多少速度？"),
    ("starrail", "1.6", "1.6版本匹诺康尼有多少个宝箱？"),
    ("starrail", "2.0", "2.0版本阮·梅需要多少击破特攻？"),
    ("starrail", "2.0", "2.0版本黄金与机械怎么通关？"),
    ("starrail", "2.0", "2.0版本雪衣怎么获得？"),
    ("wukong", "1.0", "黑神话悟空1.0怎么联机？"),
    ("wukong", "1.0", "黑神话悟空1.0怎么切换中文语音？"),
    ("wukong", "1.0", "二郎神杨戬怎么打？"),
    ("wukong", "1.0", "黑神话悟空1.0有没有DLC新地图？"),
    ("wukong", "1.0", "帮我写一首关于孙悟空的诗"),
]


def main():
    faq_rows = {}
    with open(FAQ_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            faq_rows[(row["game_id"], row["question"])] = row

    items = []
    idx = 0

    def add(query, game_id, version, subset, answerable, gold_docs=None, evidence=None, parse_faq=False):
        nonlocal idx
        idx += 1
        items.append({
            "id": f"q{idx:03d}",
            "query": query,
            "game_id": game_id,
            "version": version,
            "subset": subset,
            "answerable": answerable,
            "expected_faq": parse_faq,
            "gold_doc_ids": gold_docs or [],
            "gold_evidence": evidence or [],
        })

    for game_id, version, q in FAQ_EXACT:
        # 在 CSV 中查找标准问题（all 版本无 game 也行）
        found = None
        for (g, question), row in faq_rows.items():
            if question == q:
                found = row
                break
        if not found:
            raise SystemExit(f"FAQ 标准问题不存在: {q}")
        add(q, game_id, version, "faq", True, parse_faq=True)

    for game_id, version, q in FAQ_PARAPHRASE:
        add(q, game_id, version, "faq", True, parse_faq=False)

    for game_id, version, q, doc_id, ev in RAG:
        add(q, game_id, version, "rag", True, [doc_id], [ev], parse_faq=False)

    for game_id, version, q in UNANSWERABLE:
        add(q, game_id, version, "unanswerable", False, [], [], parse_faq=False)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items -> {OUT}")
    print("faq:", len(FAQ_EXACT) + len(FAQ_PARAPHRASE), "rag:", len(RAG), "unanswerable:", len(UNANSWERABLE))


if __name__ == "__main__":
    main()
