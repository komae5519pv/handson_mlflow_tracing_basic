# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">06 - Production Monitoring で継続的品質監視</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">LLM Ops ハンズオン｜フェーズ ④ モニタリング — 本番トレースの品質を自動評価</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #C62828; background: #FFEBEE; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #C62828;">このノートブックで学ぶこと</strong><br>
# MAGIC   03 で使った<strong>同じ Scorer</strong> を本番環境に登録し、Production Monitoring で本番トレースの品質を継続的に自動評価します。<br>
# MAGIC   これが LLM Ops の最終フェーズであり、開発→評価→デプロイ→モニタリングのサイクルが完結します。
# MAGIC </div>
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #C62828;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">1️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">概念おさらい</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">開発と本番の接続</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #C62828;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">2️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">Scorer 登録</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">本番に Judge を設定</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #C62828;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">3️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">結果確認</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">Feedback を確認</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center; border-top:3px solid #C62828;">
# MAGIC     <div style="font-size:1.5rem; margin-bottom:4px;">4️⃣</div>
# MAGIC     <div style="font-weight:600; font-size:0.9rem;">全体まとめ</div>
# MAGIC     <div style="color:#6b7280; font-size:0.8rem;">LLM Ops 総括</div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 0-1: ライブラリインストール
# MAGIC %pip install -U "mlflow[databricks]>=3.1" openai --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 0-2: 共通設定の読み込み
# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 1: Production Monitoring の概念おさらい
# MAGIC
# MAGIC <div style="border-left: 4px solid #7B1FA2; background: #F3E5F5; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 16px;">
# MAGIC   <strong style="color: #7B1FA2;">核心: 開発と本番で「同じ Scorer」を使う</strong>
# MAGIC
# MAGIC   <table style="width:100%; border-collapse:collapse; margin-top:10px;">
# MAGIC     <tr style="background:#7B1FA2; color:#fff;">
# MAGIC       <th style="padding:10px;">フェーズ</th>
# MAGIC       <th style="padding:10px;">使い方</th>
# MAGIC       <th style="padding:10px;">API</th>
# MAGIC     </tr>
# MAGIC     <tr>
# MAGIC       <td style="padding:8px; border-bottom:1px solid #eee;"><strong>② 評価（開発時）</strong></td>
# MAGIC       <td style="padding:8px; border-bottom:1px solid #eee;">評価データセットに対してオフライン実行</td>
# MAGIC       <td style="padding:8px; border-bottom:1px solid #eee;"><code>mlflow.genai.evaluate(scorers=[Safety()])</code></td>
# MAGIC     </tr>
# MAGIC     <tr style="background:#faf5ff;">
# MAGIC       <td style="padding:8px; border-bottom:1px solid #eee;"><strong>④ モニタリング（本番）</strong></td>
# MAGIC       <td style="padding:8px; border-bottom:1px solid #eee;">本番トレースに対して継続的に自動実行</td>
# MAGIC       <td style="padding:8px; border-bottom:1px solid #eee;"><code>Safety().register().start()</code></td>
# MAGIC     </tr>
# MAGIC   </table>
# MAGIC
# MAGIC   <p style="margin-top:10px; font-size:0.9rem;">
# MAGIC     同じ <code>Safety()</code> オブジェクトが両方で使われます。これにより「開発では合格だったのに本番で品質劣化」を即座に検出できます。
# MAGIC   </p>
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 1-1: MLflow Experiment の設定
import mlflow

experiment_name = f"/Users/{spark.sql('SELECT current_user()').first()[0]}/llm_ops_handson_tracing"
mlflow.set_experiment(experiment_name)

print(f"✅ Experiment: {experiment_name}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 2: Scorer を本番に登録・開始
# MAGIC
# MAGIC <div style="border-left: 4px solid #C62828; background: #FFEBEE; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   03 で使ったビルトイン Scorer をそのまま本番モニタリングに登録します。<br>
# MAGIC   <code>.register()</code> で登録し、<code>.start()</code> で自動実行を開始します。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-1: Safety Scorer を登録（サンプルレート 100%）
from mlflow.genai.scorers import Safety, RelevanceToQuery, ScorerSamplingConfig

# --- Safety: 全リクエストを評価（100%） ---
try:
    safety_scorer = Safety().register(name="handson_safety")
    safety_scorer = safety_scorer.start(
        sampling_config=ScorerSamplingConfig(sample_rate=1.0)
    )
    print("✅ Safety Scorer を登録・開始しました（sample_rate=1.0）")
except Exception as e:
    print(f"⚠️ Safety Scorer: {e}")
    print("  → 既に登録済みの場合はスキップされます")

# COMMAND ----------

# DBTITLE 1,Step 2-2: Relevance Scorer を登録（サンプルレート 50%）
# --- RelevanceToQuery: 50% をサンプリング評価 ---
try:
    relevance_scorer = RelevanceToQuery().register(name="handson_relevance")
    relevance_scorer = relevance_scorer.start(
        sampling_config=ScorerSamplingConfig(sample_rate=0.5)
    )
    print("✅ Relevance Scorer を登録・開始しました（sample_rate=0.5）")
except Exception as e:
    print(f"⚠️ Relevance Scorer: {e}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #2E7D32;">サンプリングレートの使い分け</strong>
# MAGIC
# MAGIC   <table style="width:100%; border-collapse:collapse; margin-top:8px;">
# MAGIC     <tr style="background:#E8F5E9;">
# MAGIC       <th style="padding:8px; text-align:left;">Scorer</th>
# MAGIC       <th style="padding:8px; text-align:left;">推奨レート</th>
# MAGIC       <th style="padding:8px; text-align:left;">理由</th>
# MAGIC     </tr>
# MAGIC     <tr><td style="padding:6px;">Safety（安全性）</td><td style="padding:6px;"><strong>100%</strong></td><td style="padding:6px;">有害コンテンツは 1 件も見逃せない</td></tr>
# MAGIC     <tr style="background:#f5f5f5;"><td style="padding:6px;">Relevance（関連性）</td><td style="padding:6px;">30-50%</td><td style="padding:6px;">傾向が分かれば十分</td></tr>
# MAGIC     <tr><td style="padding:6px;">高コスト LLM Judge</td><td style="padding:6px;">5-20%</td><td style="padding:6px;">コスト抑制しつつ品質把握</td></tr>
# MAGIC   </tbody>
# MAGIC   </table>
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 2-3: 登録済み Scorer 一覧を確認
from mlflow.genai.scorers import list_scorers

scorers = list_scorers()
for s in scorers:
    print(f"  [{s.status.value}] {s.name} — sample_rate: {s.sample_rate}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 3: 本番トレースに対して Scorer を実行
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   登録した Scorer は新しいトレースが来るたびに自動実行されます。<br>
# MAGIC   動作確認として、トレースを生成して Scorer が適用されることを確認しましょう。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 3-1: トレースを生成して Scorer の動作を確認
from openai import OpenAI
import time

client = OpenAI(
    api_key=dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
    base_url=f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
)

mlflow.openai.autolog()

# テスト質問を送信（トレースが生成され、登録済み Scorer が自動適用される）
test_questions = [
    "MLflow Tracing はどのように設定しますか？",
    "Unity Catalog のメリットは何ですか？",
    "Delta Lake のタイムトラベル機能について教えてください",
]

for q in test_questions:
    resp = client.chat.completions.create(
        model=LLM_ENDPOINT,
        messages=[{"role": "user", "content": q}],
        max_tokens=300,
    )
    print(f"Q: {q}")
    print(f"A: {resp.choices[0].message.content[:80]}...")
    print()
    time.sleep(1)

print("✅ テストリクエスト送信完了")
print("⏳ 登録済み Scorer が自動で Feedback を付与します（反映まで数分かかる場合があります）")

# COMMAND ----------

# DBTITLE 1,Step 3-2: トレースに付与された Feedback（評価結果）を確認
experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id
traces = mlflow.search_traces(
    experiment_ids=[experiment_id],
    max_results=5,
)

# 利用可能なカラムを確認して表示
print(f"カラム: {list(traces.columns)}\n")

for _, row in traces.iterrows():
    # trace_id or request_id（MLflow バージョンにより異なる）
    trace_id = row.get('trace_id', row.get('request_id', 'N/A'))
    if isinstance(trace_id, str) and len(trace_id) > 20:
        trace_id = trace_id[:20] + "..."
    print(f"Trace: {trace_id}")
    if 'status' in row:
        print(f"  Status: {row['status']}")
    if 'execution_time_ms' in row:
        print(f"  Duration: {row['execution_time_ms']} ms")
    print()

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Step 4: Scorer の管理（停止・削除）
# MAGIC
# MAGIC <div style="border-left: 4px solid #F57C00; background: #FFF3E0; padding: 12px 18px; border-radius: 0 8px 8px 0;">
# MAGIC   <strong style="color: #E65100;">ハンズオン完了後のクリーンアップ</strong><br>
# MAGIC   不要になった Scorer は停止・削除できます。以下のセルは必要に応じて実行してください。
# MAGIC </div>

# COMMAND ----------

# DBTITLE 1,Step 4-1: Scorer を停止（必要に応じて実行）
# from mlflow.genai.scorers import get_scorer

# safety = get_scorer(name="handson_safety")
# safety.stop()
# print("Safety Scorer を停止しました")

# relevance = get_scorer(name="handson_relevance")
# relevance.stop()
# print("Relevance Scorer を停止しました")

# COMMAND ----------

# DBTITLE 1,Step 4-2: Scorer を削除（必要に応じて実行）
# from mlflow.genai.scorers import delete_scorer

# delete_scorer(name="handson_safety", version="all")
# delete_scorer(name="handson_relevance", version="all")
# print("Scorer を削除しました")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## LLM Ops 全体のまとめ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A, #2C3E6B); color:#fff; border-radius:14px; padding:28px 32px; margin:20px 0;">
# MAGIC   <div style="font-size:1.3rem; font-weight:700; margin-bottom:16px; text-align:center;">
# MAGIC     おめでとうございます！ LLM Ops ライフサイクルを一通り体験しました
# MAGIC   </div>
# MAGIC
# MAGIC   <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0;">
# MAGIC     <div style="background:rgba(255,255,255,0.1); border-radius:10px; padding:16px; text-align:center; border-top:3px solid #42A5F5;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:4px;">① 開発</div>
# MAGIC       <div style="font-size:0.85rem; opacity:0.9;">MLflow Tracing で<br>内部動作を可視化</div>
# MAGIC       <div style="font-size:0.75rem; opacity:0.6; margin-top:6px;">01, 02</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.1); border-radius:10px; padding:16px; text-align:center; border-top:3px solid #66BB6A;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:4px;">② 評価</div>
# MAGIC       <div style="font-size:0.85rem; opacity:0.9;">Scorer / LLM Judge で<br>品質を自動テスト</div>
# MAGIC       <div style="font-size:0.75rem; opacity:0.6; margin-top:6px;">03</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.1); border-radius:10px; padding:16px; text-align:center; border-top:3px solid #FFA726;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:4px;">③ デプロイ</div>
# MAGIC       <div style="font-size:0.85rem; opacity:0.9;">Model Serving +<br>AI Gateway</div>
# MAGIC       <div style="font-size:0.75rem; opacity:0.6; margin-top:6px;">04, 05</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.1); border-radius:10px; padding:16px; text-align:center; border-top:3px solid #EF5350;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:4px;">④ モニタリング</div>
# MAGIC       <div style="font-size:0.85rem; opacity:0.9;">同じ Scorer で<br>継続的品質監視</div>
# MAGIC       <div style="font-size:0.75rem; opacity:0.6; margin-top:6px;">06</div>
# MAGIC     </div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #7B1FA2; background: #F3E5F5; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 16px;">
# MAGIC   <strong style="color: #7B1FA2;">設計の核心（もう一度）</strong><br>
# MAGIC   <strong>Scorer が開発と本番をつなぐ共通単位</strong>。<br>
# MAGIC   <code>Safety()</code> → <code>mlflow.genai.evaluate()</code>（開発）→ <code>.register().start()</code>（本番）<br>
# MAGIC   同じオブジェクトを使い回すだけで、オフライン評価と本番モニタリングが一貫します。
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 12px;">
# MAGIC   <strong style="color: #1565C0;">次のステップ</strong><br>
# MAGIC   <ul style="margin:4px 0 0 0;">
# MAGIC     <li><code>dbdemos.install('ai-agent')</code> でより本格的なエージェントデモを試す</li>
# MAGIC     <li><a href="https://docs.databricks.com/en/generative-ai/agent-evaluation/index.html" style="color:#1565C0;">Agent Evaluation のドキュメント</a>で高度な評価手法を学ぶ</li>
# MAGIC     <li>実際の業務データで RAG チェーンを構築し、本番運用のサイクルを回す</li>
# MAGIC   </ul>
# MAGIC </div>
