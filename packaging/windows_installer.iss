; Inno Setup script for ProGen Windows Installer
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{8F6E1C4B-3D9A-4E81-A2B7-54D9E20C1F42}
AppName=ProGen
AppVersion={#AppVersion}
AppPublisher=ProGen
DefaultDirName={autopf}\ProGen
DefaultGroupName=ProGen
AllowNoIcons=yes
OutputDir=..\release
OutputBaseFilename=ProGen-Setup-Windows-x64
SetupIconFile=..\vinu\web\icon.ico
UninstallDisplayIcon={app}\ProGen.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\ProGen\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ProGen"; Filename: "{app}\ProGen.exe"
Name: "{group}\{cm:UninstallProgram,ProGen}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\ProGen"; Filename: "{app}\ProGen.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ProGen.exe"; Description: "{cm:LaunchProgram,ProGen}"; Flags: nowait postinstall skipifsilent
