import gradio as gr

from src.config import load_config
from src.data_loader import MovieLensLoader
from src.indexing.indexer import DocumentIndexer
from src.intent.classifier import RuleBasedIntentClassifier
from src.retrieval.search_engine import SearchEngine
from src.generation.llm_generator import LLMGenerator


class MovieSearchApp:
    """个性化AI电影搜索系统 - V0 主应用"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self._init_components()

    def _init_components(self):
        print("=" * 50)
        print("初始化 个性化AI电影搜索系统 V0...")
        print("=" * 50)

        data_cfg = self.config["data"]
        index_cfg = self.config["indexing"]
        llm_cfg = self.config["llm"]

        print("\n[1/4] 加载数据集...")
        self.data_loader = MovieLensLoader(
            data_dir=data_cfg["dir"],
            download_url=data_cfg.get("download_url"),
        )
        self.data_loader.load()

        print("\n[2/4] 构建向量索引...")
        self.indexer = DocumentIndexer(
            embedding_model_name=index_cfg["embedding_model"],
            persist_dir=index_cfg["persist_dir"],
            chunk_size=index_cfg["chunk_size"],
            chunk_overlap=index_cfg["chunk_overlap"],
        )
        documents = self.data_loader.get_movie_documents()
        self.indexer.build_index(documents)

        print("\n[3/4] 初始化意图分类器...")
        self.intent_classifier = RuleBasedIntentClassifier()

        print("\n[4/4] 初始化检索引擎和LLM生成器...")
        self.search_engine = SearchEngine(self.indexer)
        self.llm_generator = LLMGenerator(
            api_key=llm_cfg.get("api_key", ""),
            base_url=llm_cfg.get("base_url", "https://api.deepseek.com/v1"),
            model=llm_cfg.get("model", "deepseek-chat"),
            temperature=llm_cfg.get("temperature", 0.7),
            max_tokens=llm_cfg.get("max_tokens", 512),
        )

        print("\n" + "=" * 50)
        print("系统初始化完成！")
        print("=" * 50)

    def search(self, query: str, history: list[list[str]] | None = None) -> tuple[str, str]:
        """执行完整的搜索-生成流程"""
        if not query.strip():
            return "", "请输入搜索内容。"

        intent = self.intent_classifier.classify(query)

        results = self.search_engine.search(
            query=query,
            intent=intent,
            top_k=self.config["indexing"]["top_k"],
        )

        summary = self.llm_generator.generate(query, results)

        results_text = self._format_results_display(intent, results)
        return results_text, summary

    def _format_results_display(self, intent, results: list[dict]) -> str:
        lines = []
        lines.append(f"**查询意图**：{intent.category}")
        lines.append(f"**改写查询**：{intent.rewritten_query}")
        lines.append("")
        lines.append(f"**检索结果 (Top-{len(results)})**：")
        lines.append("")
        for i, r in enumerate(results, 1):
            meta = r.get("metadata", {})
            title = meta.get("title", "未知")
            genres = meta.get("genres", "").replace("|", "、")
            score = r.get("score", 0)
            lines.append(f"{i}. 《{title}》 | 类型：{genres} | 相关度：{score:.3f}")
        return "\n".join(lines)


def create_interface(app: MovieSearchApp) -> gr.Blocks:
    app_cfg = app.config.get("app", {})

    with gr.Blocks(title=app_cfg.get("title", "个性化AI电影搜索系统")) as demo:
        gr.Markdown(
            """
            # 🎬 个性化AI电影搜索系统 V0
            输入你想搜索的电影关键词，AI将为你检索相关电影并生成推荐理由。
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="搜索你想看的电影",
                    placeholder="例如：推荐几部好看的科幻电影 / 找一部像《肖申克的救赎》那样的电影 / 有什么喜剧片推荐？",
                    lines=2,
                )
                with gr.Row():
                    search_btn = gr.Button("🔍 搜索", variant="primary", scale=1)
                    clear_btn = gr.Button("🗑️ 清除", scale=1)

        with gr.Row():
            with gr.Column(scale=1):
                results_output = gr.Markdown(label="检索结果", value="等待搜索...")
            with gr.Column(scale=1):
                summary_output = gr.Markdown(label="AI推荐理由", value="等待搜索...")

        gr.Markdown(
            """
            ---
            ### 💡 搜索示例
            - `推荐几部好看的科幻电影`
            - `找一部像《肖申克的救赎》那样的剧情片`
            - `有什么搞笑的喜剧片？`
            - `最近有什么值得看的动画电影？`
            - `推荐经典的动作片`
            """
        )

        search_btn.click(
            fn=app.search,
            inputs=[query_input],
            outputs=[results_output, summary_output],
        )
        clear_btn.click(
            fn=lambda: ("", "", ""),
            inputs=[],
            outputs=[query_input, results_output, summary_output],
        )

    return demo


if __name__ == "__main__":
    app = MovieSearchApp()
    demo = create_interface(app)
    demo.launch(
        server_port=app.config.get("app", {}).get("server_port", 7860),
        share=False,
    )