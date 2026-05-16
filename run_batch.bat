@echo off
setlocal enabledelayedexpansion

set PYTHON_SCRIPT=embed_iemocap.py
set SAMPLES_PER_RUN=80
set MAX_LOOPS=200

set /a loop=0

:loop
    set /a loop+=1
    echo ==============================================
    echo  Loop !loop! / %MAX_LOOPS%  (processing up to %SAMPLES_PER_RUN% samples)
    echo ==============================================
    
    uv run %PYTHON_SCRIPT% --samples_per_run %SAMPLES_PER_RUN%  --device xpu
    
    if %errorlevel% neq 0 (
        echo uv run exited with error code %errorlevel%. Stopping.
        goto :end
    )

    if !loop! geq %MAX_LOOPS% (
        echo Reached maximum loop count %MAX_LOOPS%. Stopping.
        goto :end
    )

    :: 可选：短暂暂停，让系统冷却
    timeout /t 2 >nul
    goto :loop

:end
echo All batches finished or stopped.
pause