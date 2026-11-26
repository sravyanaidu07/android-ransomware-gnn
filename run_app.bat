@echo off
echo ======================================================================
echo Launching Android Ransomware Detection GNN Marketplace Portal...
echo Candidate: Gubili Sravya (23ME1A4666)
echo ======================================================================

set OMP_NUM_THREADS=1
C:\Users\sravy\gnn_env\Scripts\streamlit.exe run app.py --server.port 8501
pause
