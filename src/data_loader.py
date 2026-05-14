import os
import zipfile
import urllib.request
from typing import Optional

import pandas as pd


class MovieLensLoader:
    """MovieLens-1M 数据集加载与预处理"""

    def __init__(self, data_dir: str = "data/ml-1m", download_url: Optional[str] = None):
        self.data_dir = data_dir
        self.download_url = download_url or "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
        self.movies: Optional[pd.DataFrame] = None
        self.ratings: Optional[pd.DataFrame] = None
        self.users: Optional[pd.DataFrame] = None

    def download(self) -> None:
        if os.path.exists(self.data_dir) and os.listdir(self.data_dir):
            print(f"数据集已存在于 {self.data_dir}")
            return

        os.makedirs(os.path.dirname(self.data_dir), exist_ok=True)
        zip_path = self.data_dir + ".zip"
        print(f"正在下载 MovieLens-1M 数据集...")
        urllib.request.urlretrieve(self.download_url, zip_path)
        print(f"下载完成，正在解压...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(os.path.dirname(self.data_dir))
        os.remove(zip_path)
        print(f"数据集已解压至 {self.data_dir}")

    def load(self) -> None:
        self.download()

        movies_path = os.path.join(self.data_dir, "movies.dat")
        ratings_path = os.path.join(self.data_dir, "ratings.dat")
        users_path = os.path.join(self.data_dir, "users.dat")

        self.movies = pd.read_csv(
            movies_path, sep="::", engine="python",
            names=["movie_id", "title", "genres"], encoding="latin-1"
        )

        self.ratings = pd.read_csv(
            ratings_path, sep="::", engine="python",
            names=["user_id", "movie_id", "rating", "timestamp"], encoding="latin-1"
        )

        self.users = pd.read_csv(
            users_path, sep="::", engine="python",
            names=["user_id", "gender", "age", "occupation", "zip_code"], encoding="latin-1"
        )

        print(f"已加载 {len(self.movies)} 部电影, {len(self.ratings)} 条评分, {len(self.users)} 位用户")

    def get_movie_documents(self) -> list[dict]:
        """将电影元数据转换为文档列表，用于向量索引"""
        if self.movies is None:
            self.load()

        documents = []
        for _, row in self.movies.iterrows():
            genres = row["genres"].replace("|", "、")
            text = f"电影《{row['title']}》，类型：{genres}。"
            documents.append({
                "movie_id": int(row["movie_id"]),
                "title": row["title"],
                "genres": row["genres"],
                "text": text,
            })
        return documents

    def get_user_positive_movies(self, user_id: int, min_rating: float = 4.0) -> list[int]:
        """获取用户高评分电影列表"""
        if self.ratings is None:
            self.load()
        user_ratings = self.ratings[self.ratings["user_id"] == user_id]
        positive = user_ratings[user_ratings["rating"] >= min_rating]
        return positive["movie_id"].tolist()

    def get_movie_by_id(self, movie_id: int) -> Optional[dict]:
        if self.movies is None:
            self.load()
        row = self.movies[self.movies["movie_id"] == movie_id]
        if row.empty:
            return None
        row = row.iloc[0]
        return {
            "movie_id": int(row["movie_id"]),
            "title": row["title"],
            "genres": row["genres"],
        }

    def get_movie_popularity(self) -> pd.Series:
        """计算每部电影的评分次数（流行度）"""
        if self.ratings is None:
            self.load()
        return self.ratings.groupby("movie_id").size().sort_values(ascending=False)