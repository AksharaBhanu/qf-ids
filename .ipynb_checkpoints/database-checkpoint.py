import sqlite3

def init_db():
    conn = sqlite3.connect("logs.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        attack_detected BOOLEAN,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


def insert_log(status):
    conn = sqlite3.connect("logs.db")
    c = conn.cursor()

    c.execute("INSERT INTO logs (attack_detected) VALUES (?)", (status,))

    conn.commit()
    conn.close()


def get_logs():
    conn = sqlite3.connect("logs.db")
    c = conn.cursor()

    c.execute("SELECT * FROM logs ORDER BY timestamp DESC")
    data = c.fetchall()

    conn.close()
    return data