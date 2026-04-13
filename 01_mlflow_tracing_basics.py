# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">01 - MLflow Tracing の基本</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">LLM Ops ハンズオン｜フェーズ ① 開発 — トレースを体験する</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #1565C0;">このノートブックで学ぶこと</strong><br>
# MAGIC   MLflow Tracing を使って、LLM の呼び出しを「見える化」します。<br>
# MAGIC   <strong>Trace（トレース）</strong> と <strong>Span（スパン）</strong> の概念を実際にコードを動かして理解しましょう。
# MAGIC </div>
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">1️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">セットアップ</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">ライブラリ準備</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">2️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">自動トレース</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">LLM呼び出しを記録</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">3️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">手動トレース</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">独自関数をスパン化</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #1565C0;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">4️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">トレース検索</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">記録の確認・分析</div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 1: セットアップ
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   必要なライブラリをインストールし、MLflow の Experiment（実験）を設定します。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 1-1: ライブラリインストール
# MAGIC %pip install -U "mlflow[databricks]>=3.1" openai --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 1-2: 共通設定の読み込み
# MAGIC %run ./00_config

# COMMAND ----------

# DBTITLE 1,Step 1-3: MLflow Experiment の設定
import mlflow

experiment_name = f"/Users/{spark.sql('SELECT current_user()').first()[0]}/llm_ops_handson_tracing"
mlflow.set_experiment(experiment_name)

print(f"✅ Experiment: {experiment_name}")
print(f"✅ LLM Endpoint: {LLM_ENDPOINT}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 2: 自動トレース — LLM 呼び出しを自動記録
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">ポイント</strong><br>
# MAGIC   <code>mlflow.openai.autolog()</code> を1行追加するだけで、OpenAI SDK 経由の全ての LLM 呼び出しが自動トレースされます。<br>
# MAGIC   セルを実行すると、<strong>トレースがノートブック内にインライン表示</strong>されるのを確認してください。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-1: 自動トレースを有効化
# OpenAI SDK の全呼び出しを自動トレース
mlflow.openai.autolog()

print("✅ OpenAI 自動トレースが有効化されました")

# COMMAND ----------

# DBTITLE 1,Step 2-2: LLM を呼び出してみよう
from openai import OpenAI

# Databricks の Foundation Model API に接続（OpenAI 互換）
client = OpenAI(
    api_key=dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
    base_url=f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
)

# --- LLM に質問する ---
response = client.chat.completions.create(
    model=LLM_ENDPOINT,
    messages=[
        {"role": "system", "content": "あなたはDatabricksの専門家です。初心者にもわかりやすく日本語で回答してください。"},
        {"role": "user", "content": "MLflow とは何ですか？3文で簡潔に教えてください。"}
    ],
    max_tokens=300,
    temperature=0.7
)

print(response.choices[0].message.content)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">↑ 上のセルの実行結果を確認してください</strong><br>
# MAGIC   LLM の回答テキストの下に、<strong>トレースのインライン表示</strong>が出ているはずです。<br>
# MAGIC   クリックすると、リクエスト/レスポンスの詳細（入力メッセージ、出力テキスト、トークン数、レイテンシ）が確認できます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-3: もう1つ質問してみよう（トレースが増える）
response2 = client.chat.completions.create(
    model=LLM_ENDPOINT,
    messages=[
        {"role": "system", "content": "あなたはDatabricksの専門家です。初心者にもわかりやすく日本語で回答してください。"},
        {"role": "user", "content": "Unity Catalog とは何ですか？どんなメリットがありますか？"}
    ],
    max_tokens=300,
    temperature=0.7
)

print(response2.choices[0].message.content)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 3: 手動トレース — 独自関数をスパン化する
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #1565C0;">なぜ手動トレースが必要？</strong><br>
# MAGIC   自動トレースは LLM 呼び出しだけを記録しますが、実際のアプリは「前処理 → LLM → 後処理」のように複数ステップがあります。<br>
# MAGIC   <code>@mlflow.trace</code> デコレータを使うと、独自の関数もスパンとしてトレースに含められます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 3-1: 複数ステップの処理をトレースする
import mlflow

@mlflow.trace(name="前処理", span_type="PARSER")
def preprocess(user_input: str) -> str:
    """ユーザー入力をクリーニング"""
    cleaned = user_input.strip()
    cleaned = cleaned.replace("　", " ")  # 全角スペース除去
    return cleaned

@mlflow.trace(name="プロンプト構築", span_type="CHAIN")
def build_prompt(question: str) -> list:
    """システムプロンプトとユーザー質問を組み立て"""
    return [
        {"role": "system", "content": "あなたはDatabricksの専門家です。日本語で簡潔に回答してください。"},
        {"role": "user", "content": question}
    ]

@mlflow.trace(name="後処理", span_type="PARSER")
def postprocess(response_text: str) -> dict:
    """回答をフォーマットして返す"""
    return {
        "answer": response_text,
        "char_count": len(response_text),
        "language": "ja"
    }

@mlflow.trace(name="Q&A パイプライン全体", span_type="CHAIN")
def qa_pipeline(user_input: str) -> dict:
    """前処理 → プロンプト構築 → LLM呼び出し → 後処理 の全体フロー"""
    # Step 1: 前処理
    cleaned_input = preprocess(user_input)

    # Step 2: プロンプト構築
    messages = build_prompt(cleaned_input)

    # Step 3: LLM 呼び出し（自動トレースされる）
    response = client.chat.completions.create(
        model=LLM_ENDPOINT,
        messages=messages,
        max_tokens=300,
        temperature=0.7
    )
    answer_text = response.choices[0].message.content

    # Step 4: 後処理
    result = postprocess(answer_text)
    return result

# --- 実行 ---
result = qa_pipeline("　Delta Lake って何ですか？　")
print(result["answer"])

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">↑ トレースのツリー構造を確認してください</strong><br>
# MAGIC   「Q&A パイプライン全体」の中に、「前処理」→「プロンプト構築」→「LLM呼び出し」→「後処理」が<strong>ネストされたツリー構造</strong>で表示されています。<br>
# MAGIC   各スパンをクリックすると、入力・出力・実行時間がそれぞれ確認できます。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 4: トレースの検索と確認
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   記録されたトレースは MLflow の API でプログラム的に検索・取得できます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 4-1: トレース一覧を取得
experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id
traces = mlflow.search_traces(
    experiment_ids=[experiment_id],
    max_results=10
)

# response カラムに複雑なオブジェクトが含まれるため、文字列に変換して表示
traces_display = traces.copy()
for col in traces_display.columns:
    traces_display[col] = traces_display[col].astype(str)
display(spark.createDataFrame(traces_display))

# COMMAND ----------

# DBTITLE 1,Step 4-2: トレースのカラム情報を確認
print(f"トレース件数: {len(traces)}")
print(f"カラム: {list(traces.columns)}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## まとめ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1565C0, #1976d2); color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="font-size:1.1rem; font-weight:700; margin-bottom:10px;">このノートブックで学んだこと</div>
# MAGIC   <ul style="margin:0; padding-left:20px; line-height:2;">
# MAGIC     <li><strong>Trace</strong> = 1回のリクエスト全体の記録、<strong>Span</strong> = その中の各処理ステップ</li>
# MAGIC     <li><code>mlflow.openai.autolog()</code> で LLM 呼び出しを<strong>自動トレース</strong></li>
# MAGIC     <li><code>@mlflow.trace</code> デコレータで独自関数を<strong>手動トレース</strong></li>
# MAGIC     <li>トレースは<strong>Notebook にインライン表示</strong>されるので直感的にデバッグ可能</li>
# MAGIC     <li><code>mlflow.search_traces()</code> で過去のトレースを検索・分析</li>
# MAGIC   </ul>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 16px;">
# MAGIC   <strong style="color: #2E7D32;">次のノートブック →</strong> <code>02_rag_chain_with_tracing</code><br>
# MAGIC   RAG チェーンを構築し、検索 → コンテキスト取得 → LLM生成 の全フローをトレースで可視化します。
# MAGIC </div>
