import path from 'node:path'
import {finalizePresentation} from 'file:///~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/artifact_tool_utils.mjs'
const dir=process.cwd(),ct='~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/',tbl=[7,8,10,12,13,14,15,16,17,18,19,20,21],id=process.argv[2]
const result=await finalizePresentation({workspaceDir:dir,candidatePath:path.resolve('staged.pptx'),finalPath:path.resolve('out/'+id+'.pptx'),pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1221-1159-0_26.1221.1159.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',integrityValidatorPath:ct+'inspect_presentation_package_integrity.py',layoutValidatorPath:ct+'inspect_presentation_layout_geometry.py',requiredNativeTableOwnerSlides:tbl,requiredNativeChartOwnerSlides:[6,17,20],explicitTotalSlideCount:23,layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--cover-role','cover',...tbl.flatMap(n=>['--require-native-table-slide',String(n)])],fontPolicy:{basis:'design',families:['Microsoft YaHei']},verifyArtifactToolImport:true,receiptPath:path.resolve(id+'.json')})
console.log('done')



