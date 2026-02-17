#!/usr/bin/env python3
"""Database schema inspector"""
import sqlite3
from pathlib import Path

print("\n" + "="*70)
print("DATABASE SCHEMA INSPECTOR")
print("="*70)

# Check data/runs.db
print("\n📂 DATA/RUNS.DB SCHEMA:")
print("="*70)

db_path = Path("data/runs.db")
if not db_path.exists():
    print(f"⚠️  Database not found: {db_path}")
else:
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    print(f"\nTables found: {len(tables)}")
    for table in tables:
        table_name = table[0]
        print(f"\n🔹 Table: {table_name}")
        
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        
        print(f"   Columns ({len(columns)}):")
        for col in columns:
            col_name = col[1]
            col_type = col[2]
            print(f"      - {col_name:<20} ({col_type})")
        
        cursor.execute(f"SELECT COUNT(*) FROM {table_name};")
        count = cursor.fetchone()[0]
        print(f"   Rows: {count}")
    
    conn.close()

# Check data/results/benchmark_results.db
print("\n" + "="*70)
print("📂 DATA/RESULTS/BENCHMARK_RESULTS.DB SCHEMA:")
print("="*70)

db_path2 = Path("data/results/benchmark_results.db")
if not db_path2.exists():
    print(f"⚠️  Database not found: {db_path2}")
else:
    conn = sqlite3.connect(str(db_path2))
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    print(f"\nTables found: {len(tables)}")
    for table in tables:
        table_name = table[0]
        print(f"\n🔹 Table: {table_name}")
        
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        
        print(f"   Columns ({len(columns)}):")
        for col in columns:
            col_name = col[1]
            col_type = col[2]
            print(f"      - {col_name:<20} ({col_type})")
        
        cursor.execute(f"SELECT COUNT(*) FROM {table_name};")
        count = cursor.fetchone()[0]
        print(f"   Rows: {count}")
    
    conn.close()

print("\n" + "="*70)
