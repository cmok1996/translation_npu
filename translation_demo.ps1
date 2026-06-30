# Start the second PowerShell window as administrator
Start-Process powershell -Verb RunAs -ArgumentList @"
    -NoExit -Command "cd '$PSScriptRoot'; .\ovms_venv\Scripts\Activate.ps1; .\ovms\setupvars.ps1; ovms --rest_port 8000 --config_path ~\models\config_4b.json"
"@

Start-Process powershell -Verb RunAs -ArgumentList @"
    -NoExit -Command "cd '$PSScriptRoot'; .\venv\Scripts\Activate.ps1; python translate_app.py"
"@