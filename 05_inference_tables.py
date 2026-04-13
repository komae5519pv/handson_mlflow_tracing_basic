# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">05 - Inference Tables で本番データを確認</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">LLM Ops ハンズオン｜フェーズ ③→④ — 本番データの自動ロギングと分析</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #E65100; background: #FFF3E0; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #E65100;">このノートブックで学ぶこと</strong><br>
# MAGIC   04 でデプロイしたエンドポイントの <strong>Inference Tables</strong>（推論テーブル）を確認します。<br>
# MAGIC   全リクエスト/レスポンスが自動で Delta テーブルに記録されており、SQL で自由に分析できます。
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #F57C00; background: #FFF3E0; padding: 12px 18px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #E65100;">前提条件</strong><br>
# MAGIC   <ul style="margin:4px 0 0 0;">
# MAGIC     <li>04 のノートブックでエンドポイントをデプロイ済みであること</li>
# MAGIC     <li>エンドポイントの AI Gateway で <strong>Inference Tables</strong> が有効化されていること</li>
# MAGIC     <li>リクエスト送信後、データが反映されるまで<strong>最大1時間</strong>かかる場合があります</li>
# MAGIC   </ul>
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 0-1: ライブラリインストール
# MAGIC %pip install -U "mlflow[databricks]>=3.1" --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 0-2: 共通設定の読み込み
# MAGIC %run ./00_config

# COMMAND ----------

# DBTITLE 1,Step 0-2: このノートブック固有の変数
ENDPOINT_NAME = "llm-ops-handson-rag"

# Inference Tables のテーブル名（規約: {catalog}.{schema}.{endpoint_name}_payload）
PAYLOAD_TABLE = f"{CATALOG}.{SCHEMA}.`{ENDPOINT_NAME}_payload`"

print(f"✅ Endpoint: {ENDPOINT_NAME}")
print(f"✅ Payload Table: {PAYLOAD_TABLE}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 1: エンドポイントに追加リクエストを送信
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   Inference Tables にデータを蓄積するため、さまざまなパターンのリクエストを送信します。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 1-1: バリエーション豊かなリクエストを送信
from openai import OpenAI
import time

client = OpenAI(
    api_key=dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
    base_url=f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
)

questions = [
    "Delta Lake と通常の Parquet の違いは何ですか？",
    "MLflow Tracing はどのように使いますか？",
    "RAG のハルシネーションを減らすにはどうすればいいですか？",
    "Inference Tables にはどんなデータが記録されますか？",
    "LLM-as-a-Judge のメリットは何ですか？",
    "Databricks の最新の株価を教えてください",  # ナレッジベース外の質問
    "Model Serving と AI Gateway の関係は？",
    "Vector Search のインデックスはどう更新されますか？",
]

for i, q in enumerate(questions):
    try:
        resp = client.chat.completions.create(
            model=ENDPOINT_NAME,
            messages=[{"role": "user", "content": q}],
            max_tokens=300,
        )
        print(f"[{i+1}/{len(questions)}] Q: {q[:40]}... → OK")
    except Exception as e:
        print(f"[{i+1}/{len(questions)}] Q: {q[:40]}... → Error: {e}")
    time.sleep(1)

print(f"\n✅ {len(questions)} 件のリクエストを送信しました")
print("⏳ Inference Tables への反映には数分〜最大1時間かかります")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 2: Inference Tables のデータを確認
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">ポイント</strong><br>
# MAGIC   Inference Tables は通常の Delta テーブルなので、SQL で自由にクエリできます。<br>
# MAGIC   データがまだ反映されていない場合は、しばらく待ってから再実行してください。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-1: Inference Tables の存在確認
# エンドポイントに関連するテーブルを検索
tables = spark.sql(f"""
  SHOW TABLES IN {CATALOG}.{SCHEMA} LIKE '*payload*'
""")
display(tables)

# COMMAND ----------

# DBTITLE 1,Step 2-2: ペイロードデータの構造を確認
try:
    df = spark.sql(f"""
        SELECT * FROM {PAYLOAD_TABLE}
        ORDER BY request_time DESC
        LIMIT 5
    """)
    display(df)
except Exception as e:
    if "TABLE_OR_VIEW_NOT_FOUND" in str(e):
        print("⚠️ Inference Tables がまだ作成されていません。")
        print("   以下を確認してください：")
        print(f"   1. エンドポイント '{ENDPOINT_NAME}' の AI Gateway で Inference Tables を有効化する")
        print("   2. 有効化後、数分〜最大1時間待ってから再実行する")
        print(f"\n   期待されるテーブル名: {PAYLOAD_TABLE}")
    else:
        raise

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #1565C0;">Inference Tables のスキーマ解説</strong>
# MAGIC
# MAGIC   <table style="width:100%; border-collapse:collapse; margin-top:8px;">
# MAGIC     <tr style="background:#e3f2fd;">
# MAGIC       <th style="padding:8px; text-align:left; border-bottom:2px solid #90CAF9;">カラム名</th>
# MAGIC       <th style="padding:8px; text-align:left; border-bottom:2px solid #90CAF9;">説明</th>
# MAGIC     </tr>
# MAGIC     <tr><td style="padding:6px;"><code>request_time</code></td><td style="padding:6px;">リクエスト受信時刻</td></tr>
# MAGIC     <tr style="background:#f5f5f5;"><td style="padding:6px;"><code>databricks_request_id</code></td><td style="padding:6px;">Databricks が付与する一意のリクエスト ID</td></tr>
# MAGIC     <tr><td style="padding:6px;"><code>request</code></td><td style="padding:6px;">リクエストの生 JSON</td></tr>
# MAGIC     <tr style="background:#f5f5f5;"><td style="padding:6px;"><code>response</code></td><td style="padding:6px;">レスポンスの生 JSON</td></tr>
# MAGIC     <tr><td style="padding:6px;"><code>status_code</code></td><td style="padding:6px;">HTTP ステータスコード（200=成功）</td></tr>
# MAGIC     <tr style="background:#f5f5f5;"><td style="padding:6px;"><code>execution_duration_ms</code></td><td style="padding:6px;">推論実行時間（ミリ秒）</td></tr>
# MAGIC     <tr><td style="padding:6px;"><code>sampling_fraction</code></td><td style="padding:6px;">サンプリング比率（1.0=100%記録）</td></tr>
# MAGIC   </table>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 3: SQL で Inference Tables を分析
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   本番運用では、Inference Tables のデータを SQL で分析してダッシュボードを構築します。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 3-1: レイテンシ分析
try:
    df_latency = spark.sql(f"""
        SELECT
          date_format(request_time, 'yyyy-MM-dd HH:mm') as time_bucket,
          COUNT(*) as request_count,
          ROUND(AVG(execution_duration_ms), 0) as avg_latency_ms,
          ROUND(MAX(execution_duration_ms), 0) as max_latency_ms,
          ROUND(MIN(execution_duration_ms), 0) as min_latency_ms
        FROM {PAYLOAD_TABLE}
        GROUP BY time_bucket
        ORDER BY time_bucket DESC
    """)
    display(df_latency)
except Exception as e:
    if "TABLE_OR_VIEW_NOT_FOUND" in str(e):
        print("⚠️ Inference Tables がまだ作成されていません。Step 2-2 の手順を確認してください。")
    else:
        raise

# COMMAND ----------

# DBTITLE 1,Step 3-2: ステータスコード別の集計
try:
    df_status = spark.sql(f"""
        SELECT
          status_code,
          COUNT(*) as count,
          ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1) as percentage
        FROM {PAYLOAD_TABLE}
        GROUP BY status_code
        ORDER BY count DESC
    """)
    display(df_status)
except Exception as e:
    if "TABLE_OR_VIEW_NOT_FOUND" in str(e):
        print("⚠️ Inference Tables がまだ作成されていません。Step 2-2 の手順を確認してください。")
    else:
        raise

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## まとめ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #E65100, #F57C00); color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="font-size:1.1rem; font-weight:700; margin-bottom:10px;">このノートブックで学んだこと</div>
# MAGIC   <ul style="margin:0; padding-left:20px; line-height:2;">
# MAGIC     <li>Inference Tables は全リクエスト/レスポンスを<strong>自動で Delta テーブルに記録</strong></li>
# MAGIC     <li>request, response, execution_duration_ms, status_code 等のデータ構造</li>
# MAGIC     <li><strong>SQL で自由に分析</strong>: レイテンシ分布、エラー率、リクエスト傾向</li>
# MAGIC     <li>Unity Catalog に保存されるため、ガバナンスとアクセス制御が効く</li>
# MAGIC   </ul>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">次のノートブック →</strong> <code>06_production_monitoring</code><br>
# MAGIC   本番トレースに対して Scorer を自動実行し、品質を継続的に監視します。<br>
# MAGIC   03 で使ったのと<strong>同じ Scorer</strong> を本番に登録する — これが LLM Ops の核心です。
# MAGIC </div>
