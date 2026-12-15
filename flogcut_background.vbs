' Starts Flogcut silently in the background (used at Windows start-up).
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = dir
sh.Run "cmd /c """ & dir & "\.venv\Scripts\python.exe"" -u serve.py >> flogcut.log 2>&1", 0, False
