# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">02 - RAG チェーンの構築とトレース</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">LLM Ops ハンズオン｜フェーズ ① 開発 — RAG の内部動作を可視化する</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #1565C0;">このノートブックで学ぶこと</strong><br>
# MAGIC   Databricks の Vector Search を使って RAG（Retrieval-Augmented Generation）チェーンを構築し、<br>
# MAGIC   <strong>検索 → コンテキスト取得 → LLM生成</strong> の全フローを MLflow Tracing で可視化します。
# MAGIC </div>
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">1️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">データ準備</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">ナレッジベース作成</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">2️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">Vector Search</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">インデックス作成</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">3️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">RAG 構築</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">検索+生成チェーン</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">4️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">トレース確認</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">内部フロー可視化</div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 1: セットアップとデータ準備
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   Databricks の機能に関する FAQ データを作成し、ナレッジベースとして Delta テーブルに保存します。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 1-1: ライブラリインストール
# MAGIC %pip install -U "mlflow[databricks]>=3.1" openai databricks-vectorsearch --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 1-2: 共通設定の読み込み
# MAGIC %run ./00_config

# COMMAND ----------

# DBTITLE 1,Step 1-3: MLflow Experiment の設定
import mlflow

experiment_name = f"/Users/{spark.sql('SELECT current_user()').first()[0]}/llm_ops_handson_tracing"
mlflow.set_experiment(experiment_name)

# このノートブック固有の変数
SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.knowledge_base"
VS_INDEX = f"{CATALOG}.{SCHEMA}.knowledge_base_index"

print(f"✅ Experiment: {experiment_name}")
print(f"✅ Source Table: {SOURCE_TABLE}")
print(f"✅ VS Index: {VS_INDEX}")

# COMMAND ----------

# DBTITLE 1,Step 1-3: ナレッジベース（FAQ データ）を作成
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

# Databricks に関する FAQ データ
faq_data = [
    (1, "Delta Lake とは何ですか？", "Delta Lake は、データレイクに信頼性をもたらすオープンソースのストレージレイヤーです。ACID トランザクション、スケーラブルなメタデータ処理、統合されたストリーミングとバッチデータ処理を提供します。Delta Lake は Apache Spark API と完全に互換性があり、既存のデータパイプラインに簡単に統合できます。タイムトラベル機能により、過去の任意の時点のデータにアクセスすることも可能です。"),
    (2, "Unity Catalog とは何ですか？", "Unity Catalog は、Databricks のデータとAIの統合ガバナンスソリューションです。データ、テーブル、モデル、関数などの全てのアセットに対して、一元的なアクセス制御、監査、リネージ、データ検出を提供します。マルチクラウド環境でも一貫したガバナンスを実現し、組織全体でデータの共有と管理を効率化します。"),
    (3, "MLflow とは何ですか？", "MLflow は、機械学習のライフサイクル全体を管理するためのオープンソースプラットフォームです。実験の追跡（Tracking）、コードのパッケージング（Projects）、モデルの管理（Model Registry）、モデルのデプロイ（Model Serving）の4つの主要コンポーネントで構成されています。最新バージョンでは GenAI アプリケーション向けの Tracing や Evaluation 機能も提供しています。"),
    (4, "Vector Search とは何ですか？", "Databricks Vector Search は、ベクトル類似性検索のためのサーバーレスサービスです。Delta テーブルに保存されたデータを自動的にベクトル化し、インデックスを作成します。Delta Sync Index を使用すると、ソーステーブルの変更が自動的にインデックスに反映されます。RAG アプリケーションの構築に最適で、OpenAI 互換の API で簡単にクエリできます。"),
    (5, "Model Serving とは何ですか？", "Databricks Model Serving は、機械学習モデルや GenAI モデルをリアルタイム推論用の REST API として公開するサービスです。Foundation Model API、外部モデル、カスタムモデルをサポートし、AI Gateway による一元的なガバナンス（レート制限、ガードレール、使用量追跡）を提供します。自動スケーリングにより、トラフィックの変動にも対応できます。"),
    (6, "Inference Tables とは何ですか？", "Inference Tables は、Model Serving エンドポイントの全リクエストとレスポンスを自動的に Delta テーブルに記録する機能です。リクエスト/レスポンスの生 JSON、実行時間、ステータスコード、MLflow トレース（エージェントの場合）が記録されます。このデータは Unity Catalog に保存され、SQL で分析したり、モニタリングダッシュボードの構築に活用できます。"),
    (7, "LLM-as-a-Judge とは何ですか？", "LLM-as-a-Judge は、LLM を審査員として使用して GenAI アプリケーションの品質を自動評価する手法です。MLflow では Scorer として実装されており、Safety（安全性）、RelevanceToQuery（関連性）、RetrievalGroundedness（根拠性）、Correctness（正確性）などのビルトイン Judge が用意されています。mlflow.genai.evaluate() で簡単に実行でき、カスタム Judge も作成可能です。"),
    (8, "RAG とは何ですか？", "RAG（Retrieval-Augmented Generation）は、外部知識を検索して LLM の生成に組み合わせるアーキテクチャパターンです。ユーザーの質問に関連する文書をベクトル検索で取得し、そのコンテキストと一緒に LLM に入力することで、より正確で最新の情報に基づく回答を生成できます。ハルシネーション（幻覚）を減らし、回答の根拠を明示できるメリットがあります。"),
    (9, "Databricks の AI Gateway とは何ですか？", "AI Gateway は、Databricks の Model Serving エンドポイントに対する企業レベルのガバナンスレイヤーです。レート制限（QPM/TPM）、AI ガードレール（有害コンテンツブロック、PII検出）、使用量追跡（トークン消費量の自動記録）、トラフィック分割とフォールバック機能を提供します。モデルのコード変更なしで適用でき、全てのデータは Unity Catalog に記録されます。"),
    (10, "MLflow Tracing とは何ですか？", "MLflow Tracing は、GenAI アプリケーションの内部動作を Trace（トレース）と Span（スパン）で記録・可視化する機能です。LLM 呼び出し、ツール実行、検索ステップなどの各処理の入出力、実行時間、メタデータが自動的に記録されます。Notebook 上でのインライン表示によるデバッグ、本番環境でのトレース記録、Production Monitoring による品質監視まで、開発から運用まで一貫して活用できます。"),
]

schema = StructType([
    StructField("id", IntegerType(), False),
    StructField("question", StringType(), False),
    StructField("content", StringType(), False),
])

df = spark.createDataFrame(faq_data, schema)
df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(SOURCE_TABLE)

# Change Data Feed を有効化（Vector Search の Delta Sync に必要）
spark.sql(f"ALTER TABLE {SOURCE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

display(spark.table(SOURCE_TABLE))
print(f"✅ ナレッジベーステーブル作成完了: {SOURCE_TABLE} ({df.count()} 件)")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 2: Vector Search インデックスの作成
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   FAQ データを Embedding してベクトルインデックスを作成します。<br>
# MAGIC   <strong>Delta Sync Index</strong> を使うと、ソーステーブルの変更が自動的にインデックスに反映されます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-1: Vector Search インデックスを作成
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient()

# 既存インデックスがあれば削除して再作成
try:
    vsc.delete_index(index_name=VS_INDEX)
    print(f"既存インデックスを削除しました: {VS_INDEX}")
except Exception:
    pass

# Delta Sync Index を作成（Embedding は自動計算）
index = vsc.create_delta_sync_index(
    endpoint_name=VS_ENDPOINT,
    index_name=VS_INDEX,
    source_table_name=SOURCE_TABLE,
    pipeline_type="TRIGGERED",
    primary_key="id",
    embedding_source_column="content",
    embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
)

print(f"✅ インデックス作成開始: {VS_INDEX}")
print("（同期完了まで数分かかります）")

# COMMAND ----------

# DBTITLE 1,Step 2-2: インデックスの同期完了を待つ
import time

index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)

while True:
    status = index.describe()
    idx_status = status.get("status", {}).get("detailed_state", "UNKNOWN")
    print(f"  Status: {idx_status}")
    if idx_status == "ONLINE_NO_PENDING_UPDATE":
        print("✅ インデックス同期完了！")
        break
    elif "FAILED" in idx_status:
        print("❌ インデックス作成失敗")
        print(status)
        break
    time.sleep(30)

# COMMAND ----------

# DBTITLE 1,Step 2-3: ベクトル検索をテスト
results = index.similarity_search(
    query_text="Delta Lake について教えて",
    columns=["id", "question", "content"],
    num_results=3
)

for doc in results.get("result", {}).get("data_array", []):
    print(f"[Score: {doc[3]:.4f}] {doc[1]}")
    print(f"  {doc[2][:80]}...\n")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 3: RAG チェーンの構築
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">ポイント</strong><br>
# MAGIC   RAG チェーンの各ステップ（検索 → プロンプト構築 → LLM生成）を <code>@mlflow.trace</code> でトレースします。<br>
# MAGIC   これにより、「どの文書が検索されたか」「どんなプロンプトが組まれたか」「何が生成されたか」が全て可視化されます。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md
# MAGIC [スパンの概念](https://docs.databricks.com/aws/ja/mlflow3/genai/tracing/span-concepts)

# COMMAND ----------

# DBTITLE 1,Step 3-1: RAG チェーンを実装
import mlflow
from openai import OpenAI

mlflow.openai.autolog()

client = OpenAI(
    api_key=dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
    base_url=f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
)

@mlflow.trace(name="ベクトル検索", span_type="RETRIEVER")
def retrieve(query: str, num_results: int = 3) -> list:
    """Vector Search でクエリに関連する文書を検索"""
    results = index.similarity_search(
        query_text=query,
        columns=["id", "question", "content"],
        num_results=num_results
    )
    docs = []
    for row in results.get("result", {}).get("data_array", []):
        docs.append({
            "id": row[0],
            "question": row[1],
            "content": row[2],
            "score": row[3]
        })
    return docs

@mlflow.trace(name="プロンプト構築", span_type="CHAIN")
def build_rag_prompt(question: str, context_docs: list) -> list:
    """検索結果をコンテキストとしてプロンプトを構築"""
    context = "\n\n---\n\n".join([
        f"【{doc['question']}】\n{doc['content']}" for doc in context_docs
    ])
    return [
        {
            "role": "system",
            "content": f"""あなたは Databricks の専門アシスタントです。
以下のコンテキスト情報のみに基づいて、ユーザーの質問に日本語で回答してください。
コンテキストにない情報は「その情報はナレッジベースにありません」と回答してください。

## コンテキスト
{context}"""
        },
        {"role": "user", "content": question}
    ]

@mlflow.trace(name="RAG チェーン", span_type="CHAIN")
def rag_chain(question: str) -> dict:
    """検索 → プロンプト構築 → LLM生成 の RAG パイプライン"""
    # Step 1: ベクトル検索
    docs = retrieve(question)

    # Step 2: プロンプト構築
    messages = build_rag_prompt(question, docs)

    # Step 3: LLM 生成
    response = client.chat.completions.create(
        model=LLM_ENDPOINT,
        messages=messages,
        max_tokens=500,
        temperature=0.3
    )

    return {
        "answer": response.choices[0].message.content,
        "source_docs": [{"id": d["id"], "question": d["question"], "score": d["score"]} for d in docs]
    }

print("✅ RAG チェーン定義完了")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 4: RAG チェーンの実行とトレース確認
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">注目ポイント</strong><br>
# MAGIC   各セルの実行後、トレースのインライン表示で以下を確認してください：
# MAGIC   <ul style="margin:4px 0 0 0;">
# MAGIC     <li>「RAG チェーン」の中に「ベクトル検索」→「プロンプト構築」→「LLM呼び出し」がネスト表示される</li>
# MAGIC     <li>「ベクトル検索」スパンを開くと、検索された文書 ID とスコアが見える</li>
# MAGIC     <li>「LLM呼び出し」スパンを開くと、実際のプロンプト全文と生成結果が見える</li>
# MAGIC   </ul>
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,質問1: Delta Lake について
result1 = rag_chain("Delta Lake って何ですか？どんなメリットがありますか？")
print(result1["answer"])
print(f"\n📚 参照元: {result1['source_docs']}")

# COMMAND ----------

# DBTITLE 1,質問2: RAG について
result2 = rag_chain("RAG とは何ですか？なぜハルシネーションを減らせるのですか？")
print(result2["answer"])
print(f"\n📚 参照元: {result2['source_docs']}")

# COMMAND ----------

# DBTITLE 1,質問3: ナレッジベースにない質問
result3 = rag_chain("Databricks の料金体系を教えてください")
print(result3["answer"])
print(f"\n📚 参照元: {result3['source_docs']}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="border-left: 4px solid #F57C00; background: #FFF3E0; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #E65100;">質問3に注目</strong><br>
# MAGIC   ナレッジベースにない質問（料金体系）に対して、モデルが「その情報はありません」と正しく回答できたか確認してください。<br>
# MAGIC   トレースで検索された文書のスコアが低いことも確認できるはずです。<br>
# MAGIC   → 次のノートブック（03）では、この品質を<strong>自動的に評価</strong>する方法を学びます。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## まとめ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1565C0, #1976d2); color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="font-size:1.1rem; font-weight:700; margin-bottom:10px;">このノートブックで学んだこと</div>
# MAGIC   <ul style="margin:0; padding-left:20px; line-height:2;">
# MAGIC     <li>FAQ データを Delta テーブルに保存し、<strong>Vector Search インデックス</strong>を作成</li>
# MAGIC     <li>検索 → プロンプト構築 → LLM生成 の <strong>RAG チェーン</strong>を構築</li>
# MAGIC     <li><code>@mlflow.trace</code> で各ステップをスパン化し、<strong>RAG 内部フローをツリー表示</strong></li>
# MAGIC     <li>トレースで「どの文書が使われたか」「スコアはいくつか」まで確認可能</li>
# MAGIC   </ul>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">次のノートブック →</strong> <code>03_evaluation_with_judges</code><br>
# MAGIC   この RAG チェーンの品質を Scorer / LLM-as-a-Judge で自動評価します。
# MAGIC </div>
