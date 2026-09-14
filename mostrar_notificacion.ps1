param(
    [string]$Titulo = "Resumen diario de picks",
    [string]$Mensaje = "Resumen listo."
)
Add-Type -AssemblyName System.Windows.Forms
$icono = New-Object System.Windows.Forms.NotifyIcon
$icono.Icon = [System.Drawing.SystemIcons]::Information
$icono.Visible = $true
$icono.BalloonTipTitle = $Titulo
$icono.BalloonTipText = $Mensaje
$icono.ShowBalloonTip(15000)
Start-Sleep -Seconds 16
$icono.Dispose()
