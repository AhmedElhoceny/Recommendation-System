"""
Run this script ONCE to create the E-CommerceDB database on SQL Server.
Usage:  python create_db.py
"""
import pyodbc
import os
from dotenv import load_dotenv

load_dotenv()

SERVER = os.getenv("DB_SERVER", "localhost,1434")
USER = os.getenv("DB_USER", "sa")
PASSWORD = os.getenv("DB_PASSWORD", "YourStrong!Passw0rd")
DB_NAME = os.getenv("DB_NAME", "E-CommerceDB")

# Connect to master (always exists) to create the target database
conn_str = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SERVER};"
    f"DATABASE=master;"
    f"UID={USER};"
    f"PWD={PASSWORD};"
    f"TrustServerCertificate=yes;"
)

try:
    conn = pyodbc.connect(conn_str, autocommit=True)
    cursor = conn.cursor()

    cursor.execute(
        f"IF NOT EXISTS (SELECT name FROM sys.databases WHERE name = N'{DB_NAME}') "
        f"CREATE DATABASE [{DB_NAME}]"
    )
    print(f"[OK] Database '{DB_NAME}' is ready.")
    cursor.close()
    conn.close()
except pyodbc.Error as e:
    print(f"[ERROR] Could not connect to SQL Server: {e}")
    print("\nTroubleshooting tips:")
    print("  1. Make sure SQL Server is running on the specified port.")
    print("  2. Enable the 'sa' login: run the following in SSMS or sqlcmd connected as sysadmin:")
    print("       ALTER LOGIN sa ENABLE;")
    print("       ALTER LOGIN sa WITH PASSWORD = 'YourStrong!Passw0rd';")
    print("  3. Enable SQL Server Authentication mode (Mixed Mode) in Server Properties.")
    print("  4. Restart the SQL Server service after changing the authentication mode.")
