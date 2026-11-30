$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

uv run --group build pyinstaller `
    --noconfirm `
    --clean `
    --onefile `
    --name AutoRobotSystem `
    --paths src `
    --collect-all cv2 `
    --distpath dist `
    --workpath build\pyinstaller `
    --specpath build\pyinstaller `
    main.py

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
