@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title Autonomous AI (Jarvis) Launcher

cd /d "%~dp0"

:MENU
cls
echo ================================================================
echo   Autonomous AI (Jarvis) 실행 런처
echo ================================================================
echo   [1] Jarvis 자율 학습 비서 CLI 실행 (jarvis.py)
echo   [2] 멀티에이전트 클러스터 실행 (Alpha / Beta / Gamma + 워치독)
echo   [3] 오프라인 로컬 시뮬레이션 실행 (local_sim)
echo   [4] 상태 조회 (inspect_cli)
echo   [5] 인간형 인지 상태 진단 (cognition_cli)
echo   [6] 가설/규칙 진단 (rules_cli)
echo   [7] 다음 토큰 예측 (predict_cli)
echo   [8] 멀티에이전트 합의 스냅샷 생성 (consensus_cli)
echo   [9] 로컬 지식베이스 폴더 학습 (local_kb)
echo   [10] 스냅샷 변화 비교 (diff_cli)
echo   [11] 자기주도 자율 학습 엔진 실행 (autonomous_engine)
echo   [12] 시각/화면 인식 상태 점검 (visual_perception)
echo   [T] 전체 단위/통합 테스트 실행 (unittest)
echo   [0] 종료
echo ================================================================
set /p "CHOICE=실행할 번호를 입력하세요: "

if "%CHOICE%"=="1" goto RUN_JARVIS
if "%CHOICE%"=="2" goto RUN_CLUSTER
if "%CHOICE%"=="3" goto RUN_LOCALSIM
if "%CHOICE%"=="4" goto RUN_INSPECT
if "%CHOICE%"=="5" goto RUN_COGNITION
if "%CHOICE%"=="6" goto RUN_RULES
if "%CHOICE%"=="7" goto RUN_PREDICT
if "%CHOICE%"=="8" goto RUN_CONSENSUS
if "%CHOICE%"=="9" goto RUN_LOCALKB
if "%CHOICE%"=="10" goto RUN_DIFF
if "%CHOICE%"=="11" goto RUN_AUTOENGINE
if "%CHOICE%"=="12" goto RUN_VISIONCHECK
if /I "%CHOICE%"=="T" goto RUN_TESTS
if "%CHOICE%"=="0" goto END

echo 잘못된 입력입니다. 다시 선택해 주세요.
timeout /t 1 >nul
goto MENU

:RUN_JARVIS
echo.
echo [실행] Jarvis 자율 학습 비서...
python -m autonomous_ai.jarvis --state jarvis_state.json
pause
goto MENU

:RUN_CLUSTER
echo.
set /p "CYCLES=진화 사이클 수 (기본 3): "
if "%CYCLES%"=="" set "CYCLES=3"
echo [실행] Alpha / Beta / Gamma 멀티에이전트 클러스터 (워치독 ON)...
python -m autonomous_ai.runner --cycles %CYCLES% --pages 1
pause
goto MENU

:RUN_LOCALSIM
echo.
set /p "ROUNDS=시뮬레이션 라운드 수 (기본 3): "
if "%ROUNDS%"=="" set "ROUNDS=3"
echo [실행] 오프라인 로컬 시뮬레이션...
python -m autonomous_ai.local_sim --rounds %ROUNDS%
pause
goto MENU

:RUN_INSPECT
echo.
set /p "STATE=상태 파일 (기본 sock_beta.json): "
if "%STATE%"=="" set "STATE=sock_beta.json"
python -m autonomous_ai.inspect_cli --state "%STATE%"
pause
goto MENU

:RUN_COGNITION
echo.
set /p "STATE=상태 파일 (기본 sock_beta.json): "
if "%STATE%"=="" set "STATE=sock_beta.json"
python -m autonomous_ai.cognition_cli --state "%STATE%"
pause
goto MENU

:RUN_RULES
echo.
set /p "STATE=상태 파일 (기본 sock_beta.json): "
if "%STATE%"=="" set "STATE=sock_beta.json"
python -m autonomous_ai.rules_cli --state "%STATE%"
pause
goto MENU

:RUN_PREDICT
echo.
set /p "STATE=상태 파일 (기본 sock_beta.json): "
if "%STATE%"=="" set "STATE=sock_beta.json"
set /p "CTX=문맥 텍스트 (예: machine learning model): "
if "%CTX%"=="" set "CTX=machine learning model training"
python -m autonomous_ai.predict_cli --state "%STATE%" %CTX%
pause
goto MENU

:RUN_CONSENSUS
echo.
echo [실행] Alpha / Beta / Gamma 합의 스냅샷 생성...
python -m autonomous_ai.consensus_cli --states sock_alpha.json sock_beta.json sock_gamma.json --out consensus_state.json
pause
goto MENU

:RUN_LOCALKB
echo.
set /p "KBDIR=학습할 로컬 문서 폴더 경로 (예: .\kb): "
if "%KBDIR%"=="" set "KBDIR=.\kb"
set /p "STATE=상태 파일 (기본 jarvis_state.json): "
if "%STATE%"=="" set "STATE=jarvis_state.json"
python -m autonomous_ai.local_kb --dir "%KBDIR%" --state "%STATE%"
pause
goto MENU

:RUN_DIFF
echo.
set /p "OLD=이전 스냅샷 파일: "
set /p "NEW=이후 스냅샷 파일: "
python -m autonomous_ai.diff_cli "%OLD%" "%NEW%"
pause
goto MENU

:RUN_AUTOENGINE
echo.
set /p "TOPIC=초기 탐색 주제 (예: 인공지능): "
if "%TOPIC%"=="" set "TOPIC=인공지능"
set /p "CYCLES=자율 학습 사이클 수 (기본 3): "
if "%CYCLES%"=="" set "CYCLES=3"
set /p "STATE=상태 파일 (기본 autonomous_state.json): "
if "%STATE%"=="" set "STATE=autonomous_state.json"
echo [실행] 자기주도 자율 학습 엔진 v9 (robots.txt 준수 / 속도제한 / 주기 재학습)...
python -m autonomous_ai.autonomous_engine --topic "%TOPIC%" --cycles %CYCLES% --state "%STATE%" --rate-limit-sec 1.0 --respect-robots --retrain-every 2 --consolidate-every 3 --anchor-size 80
pause
goto MENU

:RUN_VISIONCHECK
echo.
echo [실행] 시각/화면 인식 백엔드 상태 점검...
python -m autonomous_ai.visual_perception --check
pause
goto MENU

:RUN_TESTS
echo.
echo [실행] 전체 단위/통합 테스트...
python -m unittest discover -s tests -v
pause
goto MENU

:END
echo 종료합니다.
endlocal