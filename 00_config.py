# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,共通変数の定義
# --- カタログ・スキーマ ---
CATALOG = "konomi_demo_catalog"         # ご自身の環境に合わせて変更してください
SCHEMA = "llm_ops_handson"              # ご自身の環境に合わせて変更してください

# --- エンドポイント ---
# LLM_ENDPOINT = "databricks-claude-sonnet-4-6"               # 任意のモデルに変更してOKです
LLM_ENDPOINT = "databricks-claude-opus-4-6"                 # 任意のモデルに変更してOKです
EMBEDDING_ENDPOINT = "databricks-qwen3-embedding-0-6b"      # 固定：日本語対応のembeddingモデル

# --- ベクターサーチエンドポイント ---
VS_ENDPOINT = "ka-8f6c4a51-vs-endpoint"                     # ご自身で作成したエンドポイント名に変更してください

# --- カタログ・スキーマ初期化 ---
# spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

print(f"✅ CATALOG             :{CATALOG}")
print(f"✅ SCHEMA              :{SCHEMA}")
print(f"✅ LLM_ENDPOINT        :{LLM_ENDPOINT}")
print(f"✅ EMBEDDING_ENDPOINT  :{EMBEDDING_ENDPOINT}")
print(f"✅ VS_ENDPOINT         :{VS_ENDPOINT}")
