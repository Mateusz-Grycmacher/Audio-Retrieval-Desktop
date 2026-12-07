; Inno Setup script for Audio Retrieval Desktop (LLD §11.1-§11.2; ADR-0021, ADR-0023).
; Build (repository root, after PyInstaller produced dist\ard):
;   ISCC /DAppVersion=<version> build\windows\ard.iss
; Output: dist\ARD-Setup-<version>.exe

#ifndef AppVersion
  #error AppVersion is required: ISCC /DAppVersion=<version>
#endif

#define AppName "Audio Retrieval Desktop"
#define Root AddBackslash(SourcePath) + "..\.."

[Setup]
; Fixed forever: identifies the app for updates and the uninstaller.
AppId={{65DEB03A-A761-4F3F-A3D2-F609F27719A9}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppName}
; Per-user install without administrator rights (ADR-0023): {autopf} is
; %LOCALAPPDATA%\Programs for a non-administrative install.
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
CloseApplications=yes
RestartApplications=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
UninstallDisplayIcon={app}\ARD.exe
UninstallDisplayName={#AppName}
SetupIconFile={#Root}\build\icons\ard.ico
OutputDir={#Root}\dist
OutputBaseFilename=ARD-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern

[Languages]
Name: "polish"; MessagesFile: "compiler:Languages\Polish.isl"

[Files]
Source: "{#Root}\dist\ard\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\ARD.exe"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\ARD.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

; User data (%APPDATA%\AudioRetrieval, %LOCALAPPDATA%\AudioRetrieval) is never touched:
; the uninstaller removes only what it installed into {app}.
