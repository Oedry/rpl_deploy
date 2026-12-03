# Vérifications à lancer sous Windows AVANT chaque push (le test complet DDS se fait ensuite sous Ubuntu).
# Depuis le dossier deploy\ :   powershell -ExecutionPolicy Bypass -File g1d_mains\outils\verifier_windows.ps1
# Ne parle jamais au robot : formatage, analyse, tests, simulation MuJoCo en mémoire.

$ErrorActionPreference = "Continue"
$env:PYTHONDONTWRITEBYTECODE = "1"
$echecs = @()

function Etape([string]$titre, [scriptblock]$commande) {
    Write-Host ""
    Write-Host "=== $titre" -ForegroundColor Cyan
    & $commande
    if ($LASTEXITCODE -ne 0) {
        Write-Host "--> ECHEC (code $LASTEXITCODE)" -ForegroundColor Red
        $script:echecs += $titre
    } else {
        Write-Host "--> OK" -ForegroundColor Green
    }
}

Etape "Formatage (ruff format)" { Push-Location g1d_mains; ruff format .; Pop-Location }
Etape "Analyse (ruff check)" { Push-Location g1d_mains; ruff check .; Pop-Location }
Etape "Tests" { python -B -m pytest -q -p no:cacheprovider g1d_mains/tests }
Etape "Mutations (chaque ligne de securite cassee doit faire rougir un test)" {
    python -B -m g1d_mains.outils.verifier_mutations
}
Etape "Autotest MuJoCo (mains synthetiques, 30 s)" {
    python -B -m g1d_mains --mode sim --source synthetique --headless --duree 30 --verifier
}

Write-Host ""
if ($echecs.Count -eq 0) {
    Write-Host "Tout est OK : vous pouvez committer et pousser." -ForegroundColor Green
    exit 0
}
Write-Host "A corriger avant de pousser : $($echecs -join ' ; ')" -ForegroundColor Red
exit 1
