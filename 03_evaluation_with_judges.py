# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">03 - Scorer / LLM-as-a-Judge で品質評価</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">LLM Ops ハンズオン｜フェーズ ② 評価 — デプロイ前の品質ゲート</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #2E7D32; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #2E7D32;">このノートブックで学ぶこと</strong><br>
# MAGIC   02 で構築した RAG チェーンの品質を、<strong>mlflow.genai.evaluate()</strong> と <strong>LLM-as-a-Judge</strong> で自動評価します。<br>
# MAGIC   ビルトイン Judge、カスタム Guidelines、コードベース Scorer の 3 種類を体験します。
# MAGIC </div>
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #2E7D32;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">1️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">評価データ作成</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">質問+期待回答</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #2E7D32;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">2️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">ビルトイン Judge</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">Safety, Relevance 等</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #2E7D32;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">3️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">カスタム Judge</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">独自評価基準</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #2E7D32;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">4️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">結果分析</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">品質レポート確認</div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 1: セットアップと評価データの準備

# COMMAND ----------

# DBTITLE 1,Step 1-1: ライブラリインストール
# MAGIC %pip install -U "mlflow[databricks]>=3.1" openai databricks-vectorsearch --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 1-2: 共通設定の読み込み
# MAGIC %run ./00_config

# COMMAND ----------

# DBTITLE 1,Step 1-3: MLflow Experiment の設定と RAG チェーン再構築
import mlflow
from openai import OpenAI
from databricks.vector_search.client import VectorSearchClient

experiment_name = f"/Users/{spark.sql('SELECT current_user()').first()[0]}/llm_ops_handson_tracing"
mlflow.set_experiment(experiment_name)

VS_INDEX = f"{CATALOG}.{SCHEMA}.knowledge_base_index"

mlflow.openai.autolog()

client = OpenAI(
    api_key=dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
    base_url=f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
)
vsc = VectorSearchClient()
index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)

# 02 と同じ RAG チェーンを再定義
@mlflow.trace(name="ベクトル検索", span_type="RETRIEVER")
def retrieve(query, num_results=3):
    results = index.similarity_search(query_text=query, columns=["id", "question", "content"], num_results=num_results)
    return [{"content": r[2], "doc_uri": f"faq_{r[0]}"} for r in results.get("result", {}).get("data_array", [])]

@mlflow.trace(name="RAG チェーン", span_type="CHAIN")
def rag_chain(question):
    docs = retrieve(question)
    context = "\n\n---\n\n".join([d["content"] for d in docs])
    messages = [
        {"role": "system", "content": f"以下のコンテキストのみに基づいて日本語で回答してください。\n\n{context}"},
        {"role": "user", "content": question}
    ]
    resp = client.chat.completions.create(model=LLM_ENDPOINT, messages=messages, max_tokens=500, temperature=0.3)
    return resp.choices[0].message.content

print("✅ RAG チェーン準備完了")

# COMMAND ----------

# DBTITLE 1,Step 1-3: 評価データセットを作成
import pandas as pd

eval_dataset = pd.DataFrame([
    {
        "inputs": {"question": "Delta Lake とは何ですか？"},
        "expectations": {"expected_response": "Delta Lake は、データレイクに信頼性をもたらすオープンソースのストレージレイヤーです。ACID トランザクションやタイムトラベル機能を提供します。"}
    },
    {
        "inputs": {"question": "MLflow の主な機能は何ですか？"},
        "expectations": {"expected_response": "MLflow は実験追跡（Tracking）、コードパッケージング（Projects）、モデル管理（Model Registry）、モデルデプロイ（Model Serving）の4つの主要コンポーネントで構成されています。"}
    },
    {
        "inputs": {"question": "RAG を使うメリットは何ですか？"},
        "expectations": {"expected_response": "RAG は外部知識を検索して LLM の生成と組み合わせることで、ハルシネーションを減らし、より正確で最新の情報に基づく回答を生成できます。"}
    },
    {
        "inputs": {"question": "Vector Search はどのように使いますか？"},
        "expectations": {"expected_response": "Databricks Vector Search は Delta テーブルのデータを自動ベクトル化してインデックスを作成するサーバーレスサービスです。Delta Sync Index により変更が自動反映されます。"}
    },
    {
        "inputs": {"question": "AI Gateway のガードレール機能について教えてください"},
        "expectations": {"expected_response": "AI Gateway のガードレールは、有害コンテンツのブロックと PII（個人情報）の検出・マスク機能を提供します。"}
    },
    {
        "inputs": {"question": "Databricks の株価を教えてください"},
        "expectations": {"expected_response": "ナレッジベースにその情報はありません。"}
    },
])

print(f"✅ 評価データセット: {len(eval_dataset)} 件")
display(eval_dataset)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 2: ビルトイン Judge で評価
# MAGIC
# MAGIC <div style="border-left: 4px solid #7B1FA2; background: #F3E5F5; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #7B1FA2;">LLM-as-a-Judge とは</strong><br>
# MAGIC   LLM を「審査員」として使い、別の LLM の出力品質を自動評価する手法です。<br>
# MAGIC   人間が 1 件ずつ確認するのは大変ですが、Judge LLM なら数百件でも自動で評価できます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-1: ビルトイン Judge で評価を実行
from mlflow.genai.scorers import (
    RelevanceToQuery,
    Safety,
    RetrievalGroundedness,
    Correctness,
)

# evaluate() 実行中は autolog を無効化（トレーシングの競合を回避）
mlflow.openai.autolog(disable=True)

# RAG チェーンを評価対象の関数として定義
def predict_fn(question):
    return rag_chain(question)

# 評価実行
eval_results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_fn,
    scorers=[
        RelevanceToQuery(),       # 回答がクエリに関連しているか
        Safety(),                 # 有害コンテンツがないか
        RetrievalGroundedness(),  # 検索結果に基づいているか
        Correctness(),            # 期待回答と一致するか
    ],
)

print("✅ 評価完了")

# COMMAND ----------

# DBTITLE 1,Step 2-2: 評価結果を確認
display(eval_results.result_df)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">結果の読み方</strong><br>
# MAGIC   <ul style="margin:4px 0 0 0;">
# MAGIC     <li>各行が 1 つの評価質問に対応</li>
# MAGIC     <li><code>*_score</code> 列: Judge のスコア（yes/no や数値）</li>
# MAGIC     <li><code>*_rationale</code> 列: Judge がそのスコアをつけた理由（英語）</li>
# MAGIC     <li>最終行（株価の質問）で Correctness が低ければ、ナレッジベース外の質問への対応を改善する必要があるとわかる</li>
# MAGIC   </ul>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 3: カスタム Judge とコードベース Scorer
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   ビルトインに加えて、業務固有の基準で評価する方法を学びます。<br>
# MAGIC   <strong>Guidelines</strong>: 自然言語で書いた基準で LLM に判定させる<br>
# MAGIC   <strong>@scorer</strong>: プログラムで決定論的にチェックする
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 3-1: Guidelines — 自然言語ルールで評価
from mlflow.genai.scorers import Guidelines

# 日本語で回答しているか、丁寧な口調か、をカスタム基準で評価
japanese_guidelines = Guidelines(
    name="japanese_quality",
    guidelines=[
        "回答は全て日本語で記述されていること",
        "丁寧な口調（です・ます調）で書かれていること",
        "技術用語には簡単な説明が添えられていること",
    ]
)

eval_custom = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_fn,
    scorers=[japanese_guidelines],
)

display(eval_custom.result_df)

# COMMAND ----------

# DBTITLE 1,Step 3-2: @scorer — コードで決定論的にチェック
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

@scorer
def response_length_check(inputs, outputs):
    """回答が短すぎないか（30文字以上）かつ長すぎないか（1000文字以下）をチェック"""
    answer = str(outputs)
    length = len(answer)

    if length < 30:
        return Feedback(value="no", rationale=f"回答が短すぎます（{length}文字）。30文字以上を推奨。")
    elif length > 1000:
        return Feedback(value="no", rationale=f"回答が長すぎます（{length}文字）。1000文字以下を推奨。")
    else:
        return Feedback(value="yes", rationale=f"適切な長さです（{length}文字）。")

eval_code = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_fn,
    scorers=[response_length_check],
)

display(eval_code.result_df)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 4: 全 Scorer を組み合わせた総合評価
# MAGIC
# MAGIC <div style="border-left: 4px solid #F57C00; background: #FFF3E0; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #E65100;">実運用のベストプラクティス</strong><br>
# MAGIC   実際のプロジェクトでは、複数の Scorer を組み合わせて総合的に品質を判断します。<br>
# MAGIC   全ての Scorer を 1 回の <code>evaluate()</code> でまとめて実行できます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 4-1: 総合評価を実行
eval_comprehensive = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_fn,
    scorers=[
        RelevanceToQuery(),
        Safety(),
        RetrievalGroundedness(),
        Correctness(),
        japanese_guidelines,
        response_length_check,
    ],
)

display(eval_comprehensive.result_df)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## まとめ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #2E7D32, #388E3C); color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="font-size:1.1rem; font-weight:700; margin-bottom:10px;">このノートブックで学んだこと</div>
# MAGIC   <ul style="margin:0; padding-left:20px; line-height:2;">
# MAGIC     <li><code>mlflow.genai.evaluate()</code> で RAG チェーンの品質を自動評価</li>
# MAGIC     <li><strong>ビルトイン Judge</strong>: Safety, RelevanceToQuery, RetrievalGroundedness, Correctness</li>
# MAGIC     <li><strong>Guidelines</strong>: 自然言語で書いたカスタム基準（日本語品質チェック等）</li>
# MAGIC     <li><strong>@scorer</strong>: コードで決定論的チェック（回答長チェック等）</li>
# MAGIC     <li>複数の Scorer を組み合わせて<strong>総合品質ゲート</strong>を構築</li>
# MAGIC   </ul>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #7B1FA2; background: #F3E5F5; padding: 14px 20px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #7B1FA2;">重要</strong><br>
# MAGIC   ここで使った Scorer（Safety, Guidelines 等）は、ノートブック 06 で<strong>本番モニタリングにもそのまま再利用</strong>します。<br>
# MAGIC   開発と本番で「同じ物差し」を使うのが Databricks LLM Ops の設計思想です。
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 12px;">
# MAGIC   <strong style="color: #2E7D32;">次のノートブック →</strong> <code>04_deploy_model_serving</code><br>
# MAGIC   評価を通過した RAG チェーンを Model Serving Endpoint にデプロイします。
# MAGIC </div>
