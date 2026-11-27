@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

:: =====================================================================================================================
:: Colony-state VAE study (paper subset): reference, input presence, residual decoder and chronological split.
:: Self-contained: every path is relative to this script's folder, so the folder can be moved anywhere. Expected layout:
::   run_nn.py, beehive\, mmvae\           the network code
::   WinterBeeData\spectra\                WinterBee_spectra_ch1_batch_N.npy + WinterBee_spectra_datetimes_batch_N.npy
::   WinterBeeData\internal\               WinterBeeInternal.csv  (in-hive logger)
::   WinterBeeData\external\               WinterBeeExternal.csv  (weather station)
::
:: Parts (PARTS, default "A B E G"); approximate GPU time on the RTX 3060 (about 45 min per reference run):
::   A  reference configuration, 3 seeds (seed spread = the noise floor of every comparison)              ~2.5 h
::   B  input presence: sound / hive / weather alone and combined; absolute T only vs dT only            ~7 h
::   E  E04: residual decoder                                                                             ~0.8 h
::   G  G01: chronological split (extrapolation to the end of the season)                                 ~0.8 h
:: Finished runs are skipped, so re-running resumes; delete a run folder to repeat it.
::
:: Protocol
::   - Two prepared datasets, both purged with a 480-min gap, so every run on a dataset is scored on the same rows:
::       main    interleaved 70/10/20 day blocks, faulty 1-22 Nov 2025 recordings excluded (parts A, B, E)
::       chrono  chronological split (last 20 %% of the season = test): extrapolation in time (G01)
::   - Every run is evaluated twice: on the test split with all figures (plots\) and on the validation split
::     (plots_val\, tables only). Choose between configurations on VALIDATION; report test once for the choice.
::   - Errors are standardised (compare only runs on the same dataset).
::
:: Usage:  study_colony_state.bat
:: Optional environment variables:
::   PARTS=B E          only these parts
::   ONLY=B03_inside E04_residual    only these runs (names as listed below)
::   DRYRUN=1           print the commands without running them
::   EXTRA=...          flags appended to every run, e.g. a smoke test: EXTRA=--epochs 1 --epoch-fraction 0.01
::   STUDY=..., DATA_ROOT=..., DATA=...   other folders for the runs / prepared datasets / raw data
::                      (absolute or relative to this script's folder)
::   PY=...             Python interpreter (default: %USERPROFILE%\miniconda3\envs\TORCH_PIP if present, else "python")
:: Results: <STUDY>\<run>\{run.log, eval_val.log, models\, plots\, plots_val\}; one-line summaries in
::          <STUDY>\study_log.txt; study-wide tables study_training.csv, study_eval.csv, study_latent.csv and
::          study_efficacy.xlsx (written by beehive.collect at the end; run it any time with the printed command).
:: =====================================================================================================================

if not defined PY if exist "%USERPROFILE%\miniconda3\envs\TORCH_PIP\python.exe" set "PY=%USERPROFILE%\miniconda3\envs\TORCH_PIP\python.exe"
if not defined PY set "PY=python"
if not defined PARTS set "PARTS=A B E G"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"
set "RUN_NN=run_nn.py"
if not defined STUDY set "STUDY=experiment\study_colony_state"
if not defined DATA_ROOT set "DATA_ROOT=experiment\prepared_study"
if not defined DATA set "DATA=WinterBeeData"
for %%I in ("%STUDY%") do set "STUDY=%%~fI"
for %%I in ("%DATA_ROOT%") do set "DATA_ROOT=%%~fI"
for %%I in ("%DATA%") do set "DATA=%%~fI"
set "LOG=%STUDY%\study_log.txt"

set "DS_MAIN=%DATA_ROOT%\main"
set "DS_CHRONO=%DATA_ROOT%\chrono"
set "RAW=--spectra-dir "%DATA%\spectra" --internal-dir "%DATA%\internal" --external-dir "%DATA%\external""
set "EXCLUDE=--exclude-period 2025-11-01 2025-11-23"
set "PREP=--split-mode interleaved --train-frac 0.7 --val-frac 0.1 --split-gap-minutes 480 --context-len 180 --horizon 60"
set "EVAL=--max-eval-windows 4096"

if not defined DRYRUN if not exist "%STUDY%" mkdir "%STUDY%"
if not defined DRYRUN >>"%LOG%" echo ======== Study started %date% %time% (parts: %PARTS%) ========
echo Study folder: %STUDY%    Log: %LOG%

call :prep main "%EXCLUDE%"
call :prep chrono "%EXCLUDE% --split-mode chronological"

for %%P in (%PARTS%) do call :part_%%P

if defined DRYRUN exit /b 0
>>"%LOG%" echo ======== Study finished %date% %time% ========
"%PY%" -m beehive.collect "%STUDY%" >>"%LOG%" 2>&1
echo.
echo Study finished. Tables: %STUDY%\study_training.csv, study_eval.csv, study_latent.csv, study_efficacy.xlsx
echo Re-collect at any time:  cd /d "%~dp0" ^&^& "%PY%" -m beehive.collect "%STUDY%"
exit /b 0


:: =====================================================================================================================
:: Parts. call :run NAME DATASET "FLAGS"  (FLAGS are added to the defaults = the reference configuration)
:: =====================================================================================================================
:part_A
:: Reference configuration (defaults) and its seed spread. A01 also exports the latents of every window.
call :run A01_ref_s42  "%DS_MAIN%" "--export-latents"
call :run A02_ref_s7   "%DS_MAIN%" "--seed 7"
call :run A03_ref_s123 "%DS_MAIN%" "--seed 123"
exit /b 0

:part_B
:: Which inputs carry the colony state? Inside = hive sensors (sound, hive temperature); outside = weather.
:: Absolute T vs dT: the same modalities restricted to temperature levels or to their 60-min changes.
call :run B01_sound_only       "%DS_MAIN%" "--modalities spectra"
call :run B02_temperatures     "%DS_MAIN%" "--modalities internal external"
call :run B03_inside           "%DS_MAIN%" "--modalities spectra internal"
call :run B04_sound_weather    "%DS_MAIN%" "--modalities spectra external"
call :run B05_hive_T_only      "%DS_MAIN%" "--modalities internal"
call :run B06_outside_only     "%DS_MAIN%" "--modalities external"
call :run B07_absolute_T       "%DS_MAIN%" "--columns internal=T external=T"
call :run B08_differentials    "%DS_MAIN%" "--columns internal=dT external=dT"
call :run B09_temps_absolute   "%DS_MAIN%" "--modalities internal external --columns internal=T external=T"
call :run B10_temps_diff       "%DS_MAIN%" "--modalities internal external --columns internal=dT external=dT"
call :run B11_inside_absolute  "%DS_MAIN%" "--modalities spectra internal --columns internal=T"
call :run B12_inside_diff      "%DS_MAIN%" "--modalities spectra internal --columns internal=dT"
exit /b 0

:part_E
:: Residual decoder (forecasts the change from the last context step).
call :run E04_residual          "%DS_MAIN%" "--residual"
exit /b 0

:part_G
:: Generalisation: extrapolation to the end of the season.
call :run G01_chronological     "%DS_CHRONO%" ""
exit /b 0

:: =====================================================================================================================
:: call :prep NAME "EXTRA PREPARATION FLAGS"   ->  %DATA_ROOT%\NAME
:: =====================================================================================================================
:prep
set "DS=%DATA_ROOT%\%~1"
if exist "%DS%\prepared_dataset.npz" (
    echo [%time%] SKIP  prepare %~1
    exit /b 0
)
set "CMD="%PY%" %RUN_NN% --prepare-only --prepared-dir "%DS%" %RAW% %PREP% %~2"
if defined DRYRUN (
    echo !CMD!
    exit /b 0
)
if not exist "%DS%" mkdir "%DS%"
echo [%time%] PREP  %~1
!CMD! > "%DS%\prepare.log" 2>&1
if errorlevel 1 (
    echo [%time%] FAIL  prepare %~1 - see %DS%\prepare.log
    >>"%LOG%" echo [%date% %time%] FAIL  prepare %~1
    exit /b 1
)
>>"%LOG%" echo [%date% %time%] PREP  %~1
findstr /R /C:"^Prepared" /C:"^Split" /C:"^  train:" /C:"^  val:" /C:"^  test:" "%DS%\prepare.log" >>"%LOG%"
exit /b 0


:: =====================================================================================================================
:: call :run NAME DATASET "FLAGS"
::   1. train + evaluate on test + all figures       -> %STUDY%\NAME\run.log, models\, plots\
::   2. evaluate the same checkpoint on validation   -> %STUDY%\NAME\eval_val.log, plots_val\
:: =====================================================================================================================
:run
set "NAME=%~1"
set "DS=%~2"
set "FLAGS=%~3"
if defined ONLY (
    echo  %ONLY% | findstr /I /C:" %NAME% " >nul || exit /b 0
)
set "OUT=%STUDY%\%NAME%"
set "TEST_CMD="%PY%" %RUN_NN% --skip-prepare --prepared-dir "%DS%" --models-dir "%OUT%\models" --output-dir "%OUT%\plots" %EVAL% %FLAGS% %EXTRA%"
set "VAL_CMD="%PY%" %RUN_NN% --skip-prepare --skip-train --skip-plots --eval-split val --prepared-dir "%DS%" --models-dir "%OUT%\models" --output-dir "%OUT%\plots_val" %EVAL% %EXTRA%"
if defined DRYRUN (
    echo !TEST_CMD!
    echo !VAL_CMD!
    exit /b 0
)
if exist "%OUT%\plots_val\eval_summary.csv" (
    echo [%time%] SKIP  %NAME% - finished
    exit /b 0
)
if not exist "%OUT%" mkdir "%OUT%"
set "TRAINED="
if exist "%OUT%\run.log" findstr /C:"Pipeline complete." "%OUT%\run.log" >nul && set "TRAINED=1"
if not defined TRAINED (
    echo [%time%] START %NAME% : %FLAGS%
    >>"%LOG%" echo [%date% %time%] START %NAME% : %FLAGS%
    !TEST_CMD! > "%OUT%\run.log" 2>&1
    if errorlevel 1 (
        echo [%time%] FAIL  %NAME% - see %OUT%\run.log
        >>"%LOG%" echo [%date% %time%] FAIL  %NAME%
        exit /b 0
    )
)
!VAL_CMD! > "%OUT%\eval_val.log" 2>&1
if errorlevel 1 (
    echo [%time%] FAIL  %NAME% validation evaluation - see %OUT%\eval_val.log
    >>"%LOG%" echo [%date% %time%] FAIL  %NAME% validation evaluation
    exit /b 0
)
echo [%time%] DONE  %NAME%
>>"%LOG%" echo [%date% %time%] DONE  %NAME%
findstr /C:"Best epoch=" /C:"Model:" "%OUT%\run.log" >>"%LOG%"
for /f "tokens=*" %%L in ('findstr /C:"VAE (all inputs) forecast MSE" "%OUT%\run.log"') do >>"%LOG%" echo   test: %%L
for /f "tokens=*" %%L in ('findstr /C:"VAE (all inputs) forecast MSE" "%OUT%\eval_val.log"') do >>"%LOG%" echo   val:  %%L
findstr /C:"Active units" /C:"Mean share of the joint precision" "%OUT%\run.log" >>"%LOG%"
exit /b 0
