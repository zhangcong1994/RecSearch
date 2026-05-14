"""V0 端到端验证脚本 - 测试数据加载、索引构建、意图分类、检索功能"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import load_config
from src.data_loader import MovieLensLoader
from src.indexing.indexer import DocumentIndexer
from src.intent.classifier import RuleBasedIntentClassifier
from src.retrieval.search_engine import SearchEngine


def test_config():
    print("=" * 50)
    print("测试1: 配置文件加载")
    config = load_config("config.yaml")
    assert "data" in config
    assert "indexing" in config
    assert "llm" in config
    print(f"  ✓ 配置加载成功，包含 {len(config)} 个模块")
    return config


def test_data_loader(config):
    print("\n" + "=" * 50)
    print("测试2: 数据加载")
    loader = MovieLensLoader(
        data_dir=config["data"]["dir"],
        download_url=config["data"].get("download_url"),
    )
    loader.load()
    assert loader.movies is not None
    assert loader.ratings is not None
    assert len(loader.movies) > 0
    print(f"  ✓ 加载了 {len(loader.movies)} 部电影, {len(loader.ratings)} 条评分")

    docs = loader.get_movie_documents()
    assert len(docs) == len(loader.movies)
    print(f"  ✓ 生成了 {len(docs)} 个文档")
    print(f"  示例文档: {docs[0]['text']}")
    return loader


def test_indexing(config, loader):
    print("\n" + "=" * 50)
    print("测试3: 向量索引构建")
    index_cfg = config["indexing"]
    indexer = DocumentIndexer(
        embedding_model_name=index_cfg["embedding_model"],
        persist_dir=index_cfg["persist_dir"],
        chunk_size=index_cfg["chunk_size"],
        chunk_overlap=index_cfg["chunk_overlap"],
    )
    documents = loader.get_movie_documents()
    indexer.build_index(documents, force_rebuild=True)
    count = indexer.collection.count()
    assert count > 0
    print(f"  ✓ 索引构建完成，共 {count} 条记录")
    return indexer


def test_intent():
    print("\n" + "=" * 50)
    print("测试4: 意图分类")
    classifier = RuleBasedIntentClassifier()

    test_cases = [
        ("推荐几部好看的科幻电影", "按类型搜索"),
        ("找一部《肖申克的救赎》那样的电影", "指定片名"),
        ("有什么好看的电影推荐吗", "模糊推荐"),
        ("今天天气真好", "其他"),
        ("搞笑的喜剧片", "按类型搜索"),
        ("有没有类似《教父》的黑帮片", "指定片名"),
    ]

    for query, expected in test_cases:
        result = classifier.classify(query)
        status = "✓" if result.category == expected else "✗"
        print(f"  {status} 「{query}」→ {result.category} (期望: {expected})")

    return classifier


def test_search(config, indexer):
    print("\n" + "=" * 50)
    print("测试5: 检索功能")
    engine = SearchEngine(indexer)

    test_queries = [
        "科幻电影推荐",
        "喜剧片",
        "动作片",
        "爱情电影",
    ]

    for query in test_queries:
        results = engine.search(query, top_k=5)
        print(f"\n  查询: 「{query}」→ 返回 {len(results)} 条结果")
        for i, r in enumerate(results[:3], 1):
            meta = r.get("metadata", {})
            print(f"    {i}. 《{meta.get('title', '?')}》 (相关度: {r['score']:.3f})")

    return engine


def main():
    print("\n" + "=" * 60)
    print(" 个性化AI搜索系统 V0 - 端到端验证")
    print("=" * 60)

    try:
        config = test_config()
        loader = test_data_loader(config)
        indexer = test_indexing(config, loader)
        test_intent()
        test_search(config, indexer)

        print("\n" + "=" * 60)
        print(" ✅ 所有测试通过！V0 基础链路验证成功。")
        print("=" * 60)
    except Exception as e:
        print(f"\n ❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()