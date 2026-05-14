import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class IntentResult:
    """意图识别结果"""
    category: str
    rewritten_query: str
    original_query: str
    entities: dict = field(default_factory=dict)


class RuleBasedIntentClassifier:
    """基于规则的意图分类器（V0版本）"""

    GENRE_KEYWORDS = {
        "动作": ["动作", "打斗", "枪战", "武打", "功夫"],
        "喜剧": ["喜剧", "搞笑", "幽默", "好笑", "轻松"],
        "剧情": ["剧情", "感人", "故事", "文艺"],
        "科幻": ["科幻", "太空", "外星", "未来", "机器人", "AI"],
        "恐怖": ["恐怖", "惊悚", "吓人", "鬼", "丧尸"],
        "爱情": ["爱情", "恋爱", "浪漫", "情侣"],
        "动画": ["动画", "动漫", "卡通", "宫崎骏"],
        "悬疑": ["悬疑", "推理", "侦探", "破案"],
        "战争": ["战争", "二战", "军事"],
        "纪录片": ["纪录片", "纪录"],
        "奇幻": ["奇幻", "魔法", "魔幻"],
        "犯罪": ["犯罪", "黑帮", "警匪"],
        "冒险": ["冒险", "探险"],
        "音乐": ["音乐", "歌舞", "演唱会"],
        "西部": ["西部", "牛仔"],
        "儿童": ["儿童", "小孩", "亲子", "家庭"],
        "历史": ["历史", "古装", "古代"],
    }

    RECOMMEND_PATTERNS = [
        r"推荐.*电影",
        r"有什么.*好看的",
        r"最近.*看什么",
        r"给我.*推荐",
        r"介绍.*电影",
        r"好.*电影",
        r"值得.*看",
        r"经典.*电影",
        r"必看",
        r"好看的",
    ]

    TITLE_PATTERNS = [
        r"《(.+?)》",
        r"电影[《\s]*([^》\s]+)",
        r"看过[《\s]*([^》\s]+)",
        r"找.*[《\s]*([^》\s]+)",
    ]

    def classify(self, query: str) -> IntentResult:
        """对用户查询进行意图分类并改写"""
        query = query.strip()

        title_match = self._extract_title(query)
        if title_match:
            rewritten = f"电影《{title_match}》的详细信息"
            return IntentResult(
                category="指定片名",
                rewritten_query=rewritten,
                original_query=query,
                entities={"title": title_match},
            )

        genre_match = self._extract_genre(query)
        if genre_match:
            rewritten = f"{genre_match}类型的电影推荐"
            return IntentResult(
                category="按类型搜索",
                rewritten_query=rewritten,
                original_query=query,
                entities={"genre": genre_match},
            )

        is_recommend = self._is_recommendation(query)
        if is_recommend:
            return IntentResult(
                category="模糊推荐",
                rewritten_query=query,
                original_query=query,
                entities={},
            )

        return IntentResult(
            category="其他",
            rewritten_query=query,
            original_query=query,
            entities={},
        )

    def _extract_title(self, query: str) -> Optional[str]:
        for pattern in self.TITLE_PATTERNS:
            match = re.search(pattern, query)
            if match:
                return match.group(1).strip()
        return None

    def _extract_genre(self, query: str) -> Optional[str]:
        for genre, keywords in self.GENRE_KEYWORDS.items():
            for kw in keywords:
                if kw in query:
                    return genre
        return None

    def _is_recommendation(self, query: str) -> bool:
        for pattern in self.RECOMMEND_PATTERNS:
            if re.search(pattern, query):
                return True
        return False