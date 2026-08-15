$baseUrl = "http://127.0.0.1:8002"
$body = Get-Content "./sample_expense_request.json" -Raw

Write-Host "Testing GET /"
$health = Invoke-WebRequest -Uri "$baseUrl/" -UseBasicParsing
Write-Host "Status:" $health.StatusCode
Write-Host $health.Content
Write-Host ""

Write-Host "Testing GET /model-info"
$modelInfo = Invoke-WebRequest -Uri "$baseUrl/model-info" -UseBasicParsing
Write-Host "Status:" $modelInfo.StatusCode
Write-Host $modelInfo.Content
Write-Host ""

Write-Host "Testing POST /categorize"
$prediction = Invoke-WebRequest -Method Post -Uri "$baseUrl/categorize" -ContentType "application/json" -Body $body -UseBasicParsing
Write-Host "Status:" $prediction.StatusCode
Write-Host $prediction.Content
