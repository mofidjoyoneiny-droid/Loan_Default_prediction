# Windows host wrapper (no make needed): builds the project image and runs a
# Makefile target INSIDE it, with this folder mounted at /app so outputs
# (reports/, models/, data/) land here.
#
#   .\scripts\run.ps1 test        # unit tests in the image
#   .\scripts\run.ps1 repro       # whole pipeline in the image
#   .\scripts\run.ps1 diagnose    # environment / data / code fingerprint
#   .\scripts\run.ps1 dvc-setup   # one-time DVC init + local remote + push
#   .\scripts\run.ps1 promote     # gate, and update production if "promote"
param(
    [ValidateSet("test", "repro", "multiseed", "gate", "promote", "diagnose", "dvc-setup", "shell")]
    [string]$Task = "repro"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$image = "loan-default"
$commit = (git -C $root rev-parse --short HEAD)

docker build --build-arg GIT_COMMIT=$commit -t $image $root
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$imageId = (docker image inspect --format '{{.Id}}' $image)

if ($Task -eq "shell") {
    docker run --rm -it -v "${root}:/app" -e IMAGE_ID=$imageId $image bash
} else {
    docker run --rm -v "${root}:/app" -e IMAGE_ID=$imageId $image make $Task
}
exit $LASTEXITCODE
