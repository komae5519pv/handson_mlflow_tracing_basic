# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">04 - Model Serving にデプロイ</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">LLM Ops ハンズオン｜フェーズ ③ デプロイ — RAG チェーンを API として公開</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #E65100; background: #FFF3E0; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #E65100;">このノートブックで学ぶこと</strong><br>
# MAGIC   02 で構築した RAG チェーンを MLflow にログし、Unity Catalog に登録し、<br>
# MAGIC   <strong>Model Serving Endpoint</strong> にデプロイして API として利用できるようにします。
# MAGIC </div>
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #E65100;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">1️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">モデルをログ</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">MLflow に記録</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #E65100;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">2️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">UC に登録</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">Unity Catalog</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #E65100;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">3️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">デプロイ</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">Serving Endpoint</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #E65100;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">4️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">推論テスト</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">API 呼び出し確認</div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 0-1: ライブラリインストール
# MAGIC %pip install -U "mlflow[databricks]>=3.1" openai databricks-vectorsearch databricks-agents --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 0-2: 共通設定の読み込み
# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 1: RAG チェーンを MLflow にログする
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <code>mlflow.pyfunc</code> を使って RAG チェーンをモデルとしてパッケージングし、MLflow に記録します。<br>
# MAGIC   これにより、モデルのバージョン管理と再現性が確保されます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 1-1: MLflow Experiment の設定
import mlflow
from mlflow.models import ModelConfig

experiment_name = f"/Users/{spark.sql('SELECT current_user()').first()[0]}/llm_ops_handson_tracing"
mlflow.set_experiment(experiment_name)

MODEL_NAME = f"{CATALOG}.{SCHEMA}.databricks_assistant"

print(f"✅ Model Name: {MODEL_NAME}")

# COMMAND ----------

# DBTITLE 1,Step 1-2: モデルコードファイルを作成（code-based logging）
import mlflow

# --- モデル定義を Python ファイルとして保存 ---
# mlflow.deployments を使用（Model Serving 環境での認証を自動処理）
model_code = '''
import mlflow
from mlflow.pyfunc import ChatModel
from mlflow.types.llm import (
    ChatCompletionResponse,
    ChatMessage,
    ChatChoice,
    ChatParams,
)


class DatabricksAssistant(ChatModel):
    """Databricks に関する質問に回答する ChatModel"""

    def load_context(self, context):
        from mlflow.deployments import get_deploy_client

        self.deploy_client = get_deploy_client("databricks")
        self.llm_endpoint = context.model_config.get("llm_endpoint")

    def predict(self, context, messages: list[ChatMessage], params: ChatParams) -> ChatCompletionResponse:
        question = messages[-1].content if messages else ""
        llm_messages = [
            {"role": "system", "content": "あなたは Databricks の専門アシスタントです。日本語で簡潔に回答してください。"},
            {"role": "user", "content": question}
        ]
        resp = self.deploy_client.predict(
            endpoint=self.llm_endpoint,
            inputs={"messages": llm_messages, "max_tokens": 500, "temperature": 0.3},
        )
        answer = resp["choices"][0]["message"]["content"]
        return ChatCompletionResponse(
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=answer))]
        )


mlflow.models.set_model(DatabricksAssistant())
'''

model_code_path = "/tmp/databricks_assistant.py"
with open(model_code_path, "w") as f:
    f.write(model_code)

print("✅ モデルコードファイル作成完了")

# COMMAND ----------

# DBTITLE 1,Step 1-3: モデルを MLflow にログ（code-based logging / MLflow 3）
import os
from mlflow.models.resources import DatabricksServingEndpoint

# ログ時のモデル検証で使う認証情報を環境変数に設定
os.environ["DATABRICKS_HOST"] = f"https://{spark.conf.get('spark.databricks.workspaceUrl')}"
os.environ["DATABRICKS_TOKEN"] = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# MLflow 3: start_run() 不要、artifact_path → name、resources で依存エンドポイントを宣言
model_info = mlflow.pyfunc.log_model(
    name="databricks_assistant",
    python_model=model_code_path,
    model_config={"llm_endpoint": LLM_ENDPOINT},
    pip_requirements=[
        "mlflow[databricks]>=3.1",
    ],
    resources=[
        DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
    ],
)
print(f"✅ モデルログ完了: {model_info.model_uri}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 2: Unity Catalog にモデルを登録
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   MLflow に記録したモデルを <strong>Unity Catalog</strong> に登録します。<br>
# MAGIC   これにより、バージョン管理・アクセス制御・リネージが UC で一元管理されます。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-1: UC にモデルを登録
import mlflow

# MLflow 3 ではデフォルトで databricks-uc が使われるため、明示指定は任意
mlflow.set_registry_uri("databricks-uc")

result = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=MODEL_NAME,
)

print(f"✅ UC 登録完了: {MODEL_NAME}")
print(f"   Version: {result.version}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 3: Model Serving Endpoint にデプロイ
# MAGIC
# MAGIC <div style="border-left: 4px solid #E65100; background: #FFF3E0; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   UC に登録したモデルを <strong>Model Serving Endpoint</strong> としてデプロイします。<br>
# MAGIC   デプロイ後は REST API として外部からアクセス可能になります。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 3-1: エンドポイントにデプロイ
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput,
)

w = WorkspaceClient()
ENDPOINT_NAME = "llm-ops-handson-rag"

served_entities = [
    ServedEntityInput(
        entity_name=MODEL_NAME,
        entity_version=result.version,
        workload_size="Small",
        scale_to_zero_enabled=True,
    )
]

# 既存エンドポイントがあれば削除してから新規作成（UPDATE_FAILED 状態を回避）
try:
    existing = w.serving_endpoints.get(ENDPOINT_NAME)
    print(f"既存エンドポイント '{ENDPOINT_NAME}' を削除します...")
    w.serving_endpoints.delete(ENDPOINT_NAME)
    import time
    time.sleep(10)
except Exception:
    pass

print(f"新規エンドポイント '{ENDPOINT_NAME}' を作成します...")
w.serving_endpoints.create_and_wait(
    name=ENDPOINT_NAME,
    config=EndpointCoreConfigInput(
        name=ENDPOINT_NAME,
        served_entities=served_entities,
    ),
)

print(f"✅ デプロイ完了: {ENDPOINT_NAME}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 4: エンドポイントに推論リクエストを送信
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   デプロイしたエンドポイントに実際にリクエストを送って動作確認します。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 4-1: Foundation Model API エンドポイントにクエリ送信
from openai import OpenAI

# Foundation Model API（LLM エンドポイント）に直接クエリ
serving_client = OpenAI(
    api_key=dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
    base_url=f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
)

response = serving_client.chat.completions.create(
    model=LLM_ENDPOINT,
    messages=[{"role": "user", "content": "MLflow とは何ですか？3文で簡潔に教えてください。"}],
    max_tokens=500,
)

print(f"📨 リクエスト先: {LLM_ENDPOINT}")
print(f"📨 質問: MLflow とは何ですか？")
print(f"\n📩 レスポンス:\n{response.choices[0].message.content}")

# COMMAND ----------

# DBTITLE 1,Step 4-2: 複数リクエストを送信（Inference Tables 用）
test_questions = [
    "Delta Lake のメリットは？",
    "RAG とは何ですか？",
    "Vector Search の使い方は？",
    "AI Gateway のガードレール機能は？",
    "Unity Catalog とは？",
]

for q in test_questions:
    resp = serving_client.chat.completions.create(
        model=LLM_ENDPOINT,
        messages=[{"role": "user", "content": q}],
        max_tokens=300,
    )
    print(f"Q: {q}")
    print(f"A: {resp.choices[0].message.content[:100]}...\n")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## AI Gateway について
# MAGIC
# MAGIC <div style="border-left: 4px solid #F57C00; background: #FFF3E0; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #E65100;">AI Gateway の設定</strong><br>
# MAGIC   デプロイしたエンドポイントには、UI から以下の AI Gateway 機能を設定できます：
# MAGIC   <ul style="margin:4px 0 0 0;">
# MAGIC     <li><strong>Rate Limit</strong>: QPM/TPM をユーザー別・グループ別に制御</li>
# MAGIC     <li><strong>Guardrails</strong>: 有害コンテンツブロック、PII検出（ブロック or マスク）</li>
# MAGIC     <li><strong>Usage Tracking</strong>: トークン使用量を自動記録</li>
# MAGIC     <li><strong>Inference Tables</strong>: 全リクエスト/レスポンスを Delta テーブルに自動記録</li>
# MAGIC   </ul>
# MAGIC   Serving Endpoint の UI → 「AI Gateway」タブから設定画面を確認してみてください。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## まとめ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #E65100, #F57C00); color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="font-size:1.1rem; font-weight:700; margin-bottom:10px;">このノートブックで学んだこと</div>
# MAGIC   <ul style="margin:0; padding-left:20px; line-height:2;">
# MAGIC     <li>RAG チェーンを <code>mlflow.pyfunc</code> でモデルとしてパッケージング・ログ</li>
# MAGIC     <li><strong>Unity Catalog</strong> にモデルを登録（バージョン管理・ガバナンス）</li>
# MAGIC     <li><strong>Model Serving Endpoint</strong> にデプロイ（REST API として公開）</li>
# MAGIC     <li>エンドポイントへの推論リクエスト送信で動作確認</li>
# MAGIC     <li>AI Gateway によるガバナンス機能の概要</li>
# MAGIC   </ul>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">次のノートブック →</strong> <code>05_inference_tables</code><br>
# MAGIC   エンドポイントに記録された Inference Tables（本番データ）を SQL で確認・分析します。
# MAGIC </div>
