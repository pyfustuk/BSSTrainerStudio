Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = dir
venvPyw = dir & "\.venv\Scripts\pythonw.exe"
venvPy = dir & "\.venv\Scripts\python.exe"
setupBat = dir & "\setup_studio.bat"
If fso.FileExists(venvPyw) And fso.FileExists(venvPy) Then
    sh.Run """" & venvPyw & """ trainer_app.py", 0, False
ElseIf fso.FileExists(setupBat) Then
    sh.Run """" & setupBat & """", 1, False
End If
