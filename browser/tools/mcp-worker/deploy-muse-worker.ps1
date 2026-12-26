# Pure ASCII wrapper -> delegates to Node.js interactive wizard (zero PowerShell encoding / RemoteException issues)
node "$PSScriptRoot\setup-cloudflare.cjs"
exit $LASTEXITCODE
