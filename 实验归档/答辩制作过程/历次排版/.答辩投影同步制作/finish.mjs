import path from 'node:path'
import {finalizePresentation} from 'file:///~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/artifact_tool_utils.mjs'
const dir=process.cwd(),ct='~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/',tbl=[6,7,9,11,12,13,14,15,16,17,18,19,20],id=process.argv[2]
const result=await finalizePresentation({workspaceDir:dir,candidatePath:path.resolve('staged.pptx'),finalPath:path.resolve('out/'+id+'.pptx'),pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1221-1159-0_26.1221.1159.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',integrityValidatorPath:ct+'inspect_presentation_package_integrity.py',layoutValidatorPath:ct+'inspect_presentation_layout_geometry.py',requiredNativeTableOwnerSlides:tbl,requiredNativeChartOwnerSlides:[5,16,19],explicitTotalSlideCount:20,layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--cover-role','none',...tbl.flatMap(n=>['--require-native-table-slide',String(n)])],coverOmissionRequestQuote:'1　0:00–0:25 | 墨镜在扶手椅右侧，候选 A 是右侧的碗，B 是左侧的碗。两条指令只高亮新增的要求。',fontPolicy:{basis:'design',families:['Microsoft YaHei']},verifyArtifactToolImport:true,receiptPath:path.resolve(id+'.json')})
console.log('done')


