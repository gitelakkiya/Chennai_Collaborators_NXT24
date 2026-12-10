import os
import duckdb

# AgentCore Runtime deploys code to a read-only /var/task — DuckDB can't
# write there. CAMPAIGN_DB_PATH (set to /tmp/campaign.duckdb at deploy time)
# overrides the default local path, which stays writable for local dev.
DB_PATH = os.environ.get(
    "CAMPAIGN_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "campaign.duckdb")
)


def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return duckdb.connect(DB_PATH)


def init_schema():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS media_plan (
            line_item_id VARCHAR PRIMARY KEY,
            campaign VARCHAR,
            channel VARCHAR,
            planned_budget DOUBLE,
            planned_geo VARCHAR,
            start_date DATE,
            end_date DATE,
            creative_id VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_performance (
            line_item_id VARCHAR,
            date DATE,
            spend DOUBLE,
            clicks INTEGER,
            conversions INTEGER,
            actual_geo VARCHAR,
            live_creative_id VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ground_truth_errors (
            line_item_id VARCHAR,
            error_type VARCHAR,
            description VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS qa_checklist (
            rule_id VARCHAR PRIMARY KEY,
            field VARCHAR,
            compare_field VARCHAR,
            check_type VARCHAR,
            param VARCHAR,
            severity VARCHAR,
            description VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pacing_rules (
            metric_id VARCHAR PRIMARY KEY,
            metric_name VARCHAR,
            applies_to VARCHAR,
            threshold DOUBLE,
            comparison VARCHAR,
            severity VARCHAR,
            description VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS provided_mp_dsp_match (
            mp_row_id VARCHAR,
            media VARCHAR,
            format VARCHAR,
            planned_budget DOUBLE,
            io_id VARCHAR,
            confidence DOUBLE,
            method VARCHAR,
            run_id VARCHAR DEFAULT 'provided-files'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS provided_qa_findings (
            rule_id INTEGER,
            level VARCHAR,
            description VARCHAR,
            status VARCHAR,
            expected VARCHAR,
            actual VARCHAR,
            evidence VARCHAR,
            source VARCHAR,
            severity VARCHAR,
            fix VARCHAR,
            unlocked_by VARCHAR,
            mp_row_id VARCHAR,
            io_id VARCHAR,
            match_confidence DOUBLE,
            run_id VARCHAR DEFAULT 'provided-files'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pacing_results (
            mp_row_id VARCHAR,
            io_id VARCHAR,
            budget DOUBLE,
            flight_start DATE,
            flight_end DATE,
            duration_days INTEGER,
            spend_to_date DOUBLE,
            expected_spend_to_date DOUBLE,
            pacing_ratio DOUBLE,
            status VARCHAR,
            evidence VARCHAR,
            source VARCHAR,
            formula VARCHAR,
            thresholds VARCHAR,
            run_id VARCHAR DEFAULT 'provided-files'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS synthetic_daily_history (
            io_id VARCHAR,
            mp_row_id VARCHAR,
            day_index INTEGER,
            date DATE,
            spend DOUBLE,
            impressions DOUBLE,
            clicks DOUBLE,
            conversions DOUBLE,
            ctr DOUBLE,
            cpa DOUBLE,
            is_synthetic BOOLEAN,
            run_id VARCHAR DEFAULT 'provided-files'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS synthetic_answer_key (
            io_id VARCHAR,
            day_index INTEGER,
            date DATE,
            anomaly_type VARCHAR,
            description VARCHAR,
            run_id VARCHAR DEFAULT 'provided-files'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS monitoring_findings (
            io_id VARCHAR,
            mp_row_id VARCHAR,
            anomaly_type VARCHAR,
            description VARCHAR,
            first_seen DATE,
            last_seen DATE,
            occurrence_count INTEGER,
            detector VARCHAR,
            evidence_days VARCHAR,
            likely_cause VARCHAR,
            recommended_action VARCHAR,
            run_id VARCHAR DEFAULT 'provided-files'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id VARCHAR PRIMARY KEY,
            created_at TIMESTAMP DEFAULT current_timestamp,
            file_type VARCHAR,
            mp_filename VARCHAR,
            dsp_filename VARCHAR,
            status VARCHAR DEFAULT 'created'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mapping_profiles (
            fingerprint VARCHAR,
            file_type VARCHAR,
            mapping_json VARCHAR,
            confirmed_at TIMESTAMP DEFAULT current_timestamp,
            confirmed_by VARCHAR,
            PRIMARY KEY (fingerprint, file_type)
        )
    """)
    # Migration for pre-existing local DBs created before run_id was added.
    for _table in ["provided_mp_dsp_match", "provided_qa_findings", "pacing_results",
                    "synthetic_daily_history", "synthetic_answer_key", "monitoring_findings"]:
        try:
            conn.execute(f"ALTER TABLE {_table} ADD COLUMN run_id VARCHAR DEFAULT 'provided-files'")
        except Exception:
            pass  # column already exists
    conn.execute("""
        CREATE SEQUENCE IF NOT EXISTS findings_seq START 1
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS findings (
            finding_id BIGINT PRIMARY KEY DEFAULT nextval('findings_seq'),
            line_item_id VARCHAR,
            date DATE,
            error_type VARCHAR,
            severity VARCHAR,
            source VARCHAR,
            description VARCHAR,
            detected_at TIMESTAMP DEFAULT current_timestamp
        )
    """)
    conn.execute("""
        CREATE SEQUENCE IF NOT EXISTS queue_seq START 1
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS approval_queue (
            queue_id BIGINT PRIMARY KEY DEFAULT nextval('queue_seq'),
            finding_id BIGINT,
            proposed_action VARCHAR,
            status VARCHAR DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT current_timestamp,
            decided_at TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE SEQUENCE IF NOT EXISTS pending_dynamo_write_seq START 1
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pending_dynamo_writes (
            id BIGINT PRIMARY KEY DEFAULT nextval('pending_dynamo_write_seq'),
            table_name VARCHAR,
            operation VARCHAR,
            payload_json VARCHAR,
            created_at TIMESTAMP DEFAULT current_timestamp,
            flushed BOOLEAN DEFAULT false
        )
    """)
    # N11 benchmark: lets the run_pacing/detect_monitoring_anomalies/
    # recommend_monitoring_actions orchestrator tools (specialists/
    # pacing_monitoring_store.py) re-read the Pacing & Monitoring tab's
    # most recently uploaded/entered input and computed output for a given
    # run_id, the same "ingest once, tools read the DB after" pattern
    # qa_check_provided_files/run_full_review already use.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pacing_monitoring_input (
            run_id VARCHAR PRIMARY KEY,
            setup_json VARCHAR,
            performance_json VARCHAR,
            as_of VARCHAR,
            manual_rows_json VARCHAR,
            saved_at TIMESTAMP DEFAULT current_timestamp
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pacing_monitoring_output (
            run_id VARCHAR,
            kind VARCHAR,
            result_json VARCHAR,
            saved_at TIMESTAMP DEFAULT current_timestamp,
            PRIMARY KEY (run_id, kind)
        )
    """)
    conn.close()


def reset_schema():
    conn = get_conn()
    for t in ["media_plan", "daily_performance", "ground_truth_errors", "findings", "approval_queue",
              "qa_checklist", "pacing_rules", "provided_mp_dsp_match", "provided_qa_findings",
              "pacing_results", "synthetic_daily_history", "synthetic_answer_key", "monitoring_findings",
              "runs", "mapping_profiles", "pending_dynamo_writes",
              "pacing_monitoring_input", "pacing_monitoring_output"]:
        conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute("DROP SEQUENCE IF EXISTS findings_seq")
    conn.execute("DROP SEQUENCE IF EXISTS queue_seq")
    conn.execute("DROP SEQUENCE IF EXISTS pending_dynamo_write_seq")
    conn.close()
    init_schema()
