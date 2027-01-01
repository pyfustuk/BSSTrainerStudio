Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = dir
venvPyw = dir & "\.venv\Scripts\pythonw.exe"
If fso.FileExists(venvPyw) Then
    sh.Run """" & venvPyw & """ trainer_app.py", 0, False
Else
    sh.Run "pythonw.exe trainer_app.py", 0, False
End If
