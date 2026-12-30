# Makes the run copy (<project>\run, a clone of main) if it is missing, and the Start menu entry "Motion Analysis". Run it from the project folder's launcher.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$run = Join-Path $root 'run'
$py = Join-Path $root '.venv\Scripts\pythonw.exe'
if (-not (Test-Path $py)) { throw "Not found: $py. Make the environment first (see README.md)." }
if (-not (Test-Path (Join-Path $run '.git'))) {
    git clone --quiet --branch main (git -C $root remote get-url origin) $run
    if ($LASTEXITCODE) { throw 'The program could not be downloaded.' }
}
$link = Join-Path ([Environment]::GetFolderPath('Programs')) 'Motion Analysis.lnk'
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
$s.TargetPath = $py
$s.Arguments = '"' + (Join-Path $run 'launcher\launch_motion.pyw') + '"'
$s.WorkingDirectory = $run
$s.IconLocation = (Join-Path $run 'launcher\motion.ico') + ',0'
$s.Description = 'Motion Analysis (rigid body dynamics)'
$s.Save()
Write-Output "Start menu entry written: $link"
