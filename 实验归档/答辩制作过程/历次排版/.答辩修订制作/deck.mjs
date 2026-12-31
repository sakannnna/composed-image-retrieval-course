import fs from 'node:fs'
import path from 'node:path'
import {Presentation,PresentationFile} from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1221-1159-0_26.1221.1159.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs'
import {defineLayoutSlot,fillLayoutSlot,addSlideNumber} from 'file:///~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/native_layout_slots.mjs'
import {makeSpeakerNotesParagraphs, applyPresentationChartFont} from 'file:///~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/artifact_tool_utils.mjs'
const fontPolicy={basis:'design',families:['Microsoft YaHei']},font=fontPolicy.families[0]
const p=Presentation.create({slideSize:{width:1280,height:720}})
const {pics,curves}=JSON.parse(fs.readFileSync('data.json'))
const talk=fs.readFileSync('script.txt','utf8').trim().split(/\r?\n/).map(a=>a.split('|'))
const bg='#FCFCFA',ink='#11233E',blue='#194CBD',warm='#AD421B',green='#006751',mut='#465971',pale='#E6EEFF',peach='#FCEDE3',faint='#EFF2F6',white='#FFFFFF'
const rect=(left,top,width,height)=>({left,top,width,height}),none={style:'solid',fill:'none',width:0}
const st=(pt=18,color=ink,bold=false,alignment='left')=>({typeface:font,fontSize:pt+'pt',color,bold,alignment,verticalAlignment:'middle',wrap:'none',autoFit:'none',insets:{top:0,left:0,right:0,bottom:0}})
const master=p.masters.add('课程答辩'),lay=p.layouts.add('实验讲解');lay.setParentLayoutId(master.id)
const slot=(name,type,index,position,style)=>defineLayoutSlot(lay,{name,type,index,position,style})
const ti=slot('Title','title',0,rect(56,47,1170,76),st(32,ink,true)),su=slot('Subtitle','subtitle',1,rect(58,128,1166,48),{...st(18,mut),verticalAlignment:'top'}),se=slot('Section','body',2,rect(58,15,1164,34),st(13,blue)),fo=slot('Footnote','body',3,rect(58,661,1115,38),st(11,mut))
addSlideNumber(master,{position:rect(1175,661,49,38),style:st(12,blue,true,'right')})
let s,k=0,meta=[],names=0
function tx(t,x,y,w,h,pt=18,c=ink,b=false,a='left',f='none',n='文字'){
 let u=s.shapes.add({name:n==='Title'||n==='Panel heading'?n:n+' '+ ++names,geometry:f==='none'?'textbox':'rect',position:rect(x,y,w,h),fill:f,line:none})
 u.text=t;u.text.style=st(pt,c,b,a);return u
}
function center(t,x,y,w,h,pt=18,c=ink,b=true,f='none'){return tx(t,x,y,w,h,pt,c,b,'center',f)}
function lab(t,x,y,w,pt=18,c=ink){return tx(t,x,y,w,48,pt,c,true,'left','none','Panel heading')}
function conn(a,b,v=false,color=blue){s.shapes.connect(a,b,{kind:'straight',fromSide:v?'bottom':'right',toSide:v?'top':'left',line:{style:'solid',fill:color,width:2.6},tail:{type:'triangle',width:'med',length:'med'}})}
function pic(id,x,y,w,h){let f=pics[id];s.images.add({name:'图片_'+id+'_'+ ++names,alt:path.basename(f),blob:fs.readFileSync(f),fit:'contain',position:rect(x,y,w,h),contentType:f.endsWith('png')?'image/png':'image/jpeg'})}
function cap(id,label,x,y,w,h,c=ink,sz=17){pic(id,x,y,w,h);center(label,x,y+h+4,w,42,sz,c)}
function table(x,y,ws,hs,v,opt={}){
 const ht=v.map((_,i)=>Array.isArray(hs)?hs[i]:hs),sum=a=>a.reduce((u,r)=>u+r,0)
 let t=s.tables.add({rows:v.length,columns:ws.length,columnWidths:ws,left:x,top:y,width:sum(ws),height:sum(ht),values:v})
 t.styleOptions={headerRow:false,firstColumn:false,bandedRows:false,bandedColumns:false,totalRow:false}
 t.borders.assign({style:'solid',fill:bg,width:2.5})
 for(let i=0;i<v.length;i++){
  t.rows[i].height=ht[i]
  for(let j=0;j<ws.length;j++){
   let q=t.getCell(i,j),highlight=opt.hi===j||opt.hr===i,post=opt.post===j,clr=highlight?blue:post?warm:ink
   let [pt,c,b,f,a]=opt.cell?.(i,j)||[]
   q.fill=f??(highlight?pale:post?peach:i===0?'#E3E9F0':i%2?'#F2F5F8':'#EBEFF4')
   q.anchor='center';q.margins={left:opt.pad??15,right:opt.pad??15,top:2,bottom:2}
   q.text.style=st(pt??(i===0?opt.head??16:opt.pt??18),c??clr,b??(i===0||highlight||post),a??(j===0?'left':opt.align??'right'))
  }
 }return t
}
function curve(x,y,w,h,cat,datasets,min,max,step,fmt='0.0',sz=13){
 const sty={typeface:font,fontSize:sz+'pt',fill:mut}
 let chart=s.charts.add('line',{position:rect(x,y,w,h),categories:cat,series:datasets.map(([name,values,color])=>({name,values,valuesFormatCode:fmt==='0%'?'0.00%':'0.000',fill:color,line:{style:'solid',fill:color,width:3.8},marker:{symbol:'circle',size:cat.length>10?4:7},smooth:false})),hasLegend:datasets.length>1,legend:{position:'top',textStyle:{...sty,fill:ink}},xAxis:{textStyle:sty,tickLabelInterval:cat.length>10?4:1},yAxis:{min,max,majorUnit:step,numberFormatCode:fmt,textStyle:sty,majorGridlines:{style:'solid',fill:'#CED6E2',width:1}}})
 applyPresentationChartFont(chart,{fontFamily:font})
}
const C='experiments/cir_pilot/results/',F=C+'固定验证_20261118/',S=C+'成对训练与新场景验收_20261126/实验结果.md',M=C+'单双图机制诊断_20261209/',P=C+'属性干预与迁移_20261209/',T=C+'双路学习重排_20261209/',U=C+'全库多路召回_20261209/',X=C+'抗捷径检索_20261209/',I='experiments/icar_20261229/',IC=I+'实验报告.md',SC='experiments/scale_20261229/',PH=I+'实拍逐对核验.html，种子 41，第 19 对，w0055 和 w0057。',tr='选题调研/组合图像检索/'
const times=["0:00","0:30","1:12","1:55","2:32","3:13","3:57","4:35","5:21","5:56","6:36","7:19","7:50"]
function page(title,sub,foot,sources){
 k++;s=p.slides.add(k===1?{}:{layoutId:lay.id});s.background.fill=bg
 const sect=k<=4?'检索任务与对照题':k<=6?'视觉属性实验':k<=8?'商品检索与跨域验证':k<=12?'指令与属性约束':'答疑备查　'+talk[k-1][1]
 if(k>1)for(let [a,b] of [[ti,title],[su,sub],[se,sect],[fo,foot]])fillLayoutSlot(s,a,b)
 let [brief,cue,say]=talk[k-1];let extra=k>12?brief:(k<7?'第一位':'第二位')+'　'+times[k-1]+'–'+times[k]+'　'+cue
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[say,extra],sources})
 meta.push({title,sub,foot,sources,say,cue,brief,extra})
}
const H='What\'sUp 实拍图库，种子 41–45 分别计分后取均值。'
page('图文组合检索','','',[PH,IC+'，实拍示例。中文指令按原意简写。'])
tx('计算机视觉课程答辩',58,19,560,38,15,blue,true)
tx('成员　成员　成员　成员',687,19,536,38,14,mut,false,'right')
tx('图文组合检索',54,61,490,84,43,ink,true,'left','none','Title')
tx('哪张照片符合用户的要求？',562,76,661,62,24,ink,true,'right')
;['ref','A','B'].forEach((id,i)=>cap(id,['参考图　墨镜在右侧','A　碗在右侧','B　碗在左侧'][i],56+396*i,163,376,282,[ink,blue,warm][i],19))
for(let i=0;i<2;i++){
 let y=516+68*i;tx(['第一问','第二问'][i],107,y,152,58,18,mut,true)
 tx('把墨镜换成碗',285,y,233,58,25)
 if(i)tx('并移到扶手椅左侧',521,y,408,58,25,warm,true)
 tx(i?'选 B':'选 A',972,y,203,58,26,i?warm:blue,true,'right')
}
page('要求在左边加一只狗，第一张图片里的狗在右边','我们复现了 LinCIR 和 SEARLE-XL 两种检索方法，再用千问给 LinCIR 返回的前十张图片打分','MA-CIR 留出集共 1,621 问。图示取第 0 号查询，展示两张候选。复核按千问的肯定与否定回答分差排序。',[tr+'05_首次实跑结果.md',F+'README.md',F+'same_reference_pairs_review.json，查询 0。',F+'candidate_coverage.json'])
{
 const a=center('参考图和指令',56,203,241,64,18,ink,true,faint),b=center('LinCIR 全库检索',349,203,272,64,18,ink,true,faint),c=center('Qwen 复核前十名',674,203,291,64,18,blue,true,pale),d=center('重新排序',1018,203,206,64,18,blue,true,pale)
 conn(a,b);conn(b,c);conn(c,d)
 cap('dog3','“在左侧加一只狗”',56,295,241,160,ink,16)
 cap('dog1','初检第一，狗在右侧',352,295,266,160,warm,16)
 cap('dog2','初检第二，狗在左侧',685,295,266,160,blue,16)
 center('狗在左侧　第 2\n狗在右侧　第 5',997,302,245,154,17,blue)
 tx('正确图片在重排前后都排第二。',57,554,596,72,20,ink,true)
 tx('整批题的首位命中率从 25.05% 升到 38.31%。',573,554,652,72,18.5,blue,true)
}
page('同一张参考图，两道题的正确答案不同','对照实验只看改动的数量。改一处就选更像原图的图片，改两处就选差别更大的图片','合成验收集有 8 个场景、96 对题。每对共用参考图和两张候选，两问都对才计分。',[S,C+'成对训练与新场景验收_20261126/predictions.json，gramophone-0-which-0、gramophone-0-which-1。','experiments/cir_pilot/data/paired_preservation_20261126/manifest.json，gramophone。'])
;['g0','g2','g3'].forEach((id,i)=>cap(id,['参考图','A　绿色喇叭、黑底座','B　绿色喇叭、白底座'][i],56+i*246,194,224,224,[ink,blue,warm][i],15))
tx('第一问　只把喇叭换成绿色，应该选 A。',58,495,722,55,20)
tx('第二问　再把底座换成白色，应该选 B。',58,552,722,55,20)
lab('一问改一处，另一问改两处',813,181,415,17)
tx('61 / 64 对',813,227,410,64,32,blue,true)
lab('两问各改一处，答案不同',813,301,414,17)
pic('g2',816,363,125,125);pic('g1',980,363,125,125)
center('只换喇叭',811,490,135,35,15);center('只换底座',975,490,135,35,15)
tx('0 / 32 对',812,533,404,65,31,warm,true)
tx('规则两次都选白底座，第一问答错。',813,596,411,46,14.5,warm,true)
tx('两道题都选对才得分。',58,605,728,40,16,mut)
page('实拍六选一，把书放到扶手椅右边','左图是参考图，右边列出六张候选中的三张。中间两张各错了一处','What\'sUp 受控六选一，共 384 问。整句答对 209 问，分项答对 320 问。并列第一按错计。',[X+'README.md，第一组与主表。',X+'results.json，g00，c8ba832a05802bf8。'])
;['book','bookU','bottleR','bookR'].forEach((id,i)=>cap(id,['参考图','书在椅面上','瓶子在右侧','书在右侧'][i],56+i*296,202,280,210,i===3?blue:ink,18))
;['','位置错了','物体错了','两项都对'].forEach((q,i)=>{if(i)center(q,56+i*296,457,280,44,17,i===3?blue:warm)})
tx('按整句判断',61,545,261,79,21,mut,true);tx('54.43%',319,533,245,96,36,ink,true)
tx('分别核对物体和位置',603,545,347,79,21,blue,true);tx('83.33%',944,533,277,96,36,blue,true,'right')
page('只问第一张图，旁边的照片也会影响回答','“第一张图里是什么物体？”同样的 96 道题，千问看单图答对 63 道，看双图答对 36 道','下图为另做的 48 组替换实验。只看第一张时，示例的回答以 book 开头。纵轴越高，模型越可能说出原来的第一个词。',[P+'README.md，具体替换实验。',P+'intervene.json，g00。',M+'README.md，第一节，96 次对照。'])
{
 const ys=[235,446]
 ;['第一张图','第二张图','问题末尾'].forEach((t,i)=>center(t,[58,239,431][i],179,[158,158,181][i],43,16,i===1?warm:i===2?blue:mut))
 let prompts=[]
 ys.forEach((y,i)=>{
  pic('book',58,y,158,118.5);pic(i?'bottleR':'bookR',239,y,158,118.5)
  center('书',58,y+121,158,42,16,mut)
  center(i?'瓶子，冲突':'书，匹配',231,y+121,174,42,16,i?warm:blue)
  prompts.push(center(i?'替换后继续算':'取出向量',431,y+24,181,70,17,blue,true,pale))
 })
 conn(prompts[0],prompts[1],true)
 tx('同层复制',535,350,117,48,14,blue,true)
 lab('替换向量后，原答案首词的对数概率平均增量',663,178,563,17)
 curve(653,239,568,314,['第12层','第16层','第21层','第25层'],[['第二张图的特征',[.373,.264,.164,.124],warm],['问题末尾',[.013,.097,.219,.306],blue]],0,.4,.1)
 tx('第 21、25 层替换问题末尾的向量影响更大。',662,569,568,60,16.5,blue,true)
}
page('用向量的相似度判断两张图片中的物品是否相同','每张照片单独输入，分别问物体和位置。取问题末尾的向量，用余弦相似度比较','左图为校准例。按家具转换方向分组。核验有 96 问，每问 3 张保留图与 3 张违反图两两比较，共 864 次，并列记半胜。',[M+'README.md，第 3 节。',M+'metrics.json，L21 与 swapped_check。',M+'ranking.json，g00，c8ba832a05802bf8，第 21 层，书 0.988645，瓶子 0.974797。'])
lab('同样问“图里的小物体是什么？”',57,206,640,20)
;['book','bookR','bottleR'].forEach((id,i)=>cap(id,['参考图','仍然是书','换成瓶子'][i],56+i*216,278,201,151,[ink,blue,warm][i],17))
center('与参考图相比',56,475,201,51,16,mut);center('0.989',272,475,201,51,23,blue);center('0.975',488,475,201,51,23,warm)
tx('参考图中是书，所以另一张书的照片应该得分更高。\n换成问位置以后，仍然按物品种类判断排序是否正确。',57,542,667,95,16.5,ink)
lab('用 24 组题选出第 21 层',750,205,475,21)
tx('另 24 组用来检查排序',751,260,473,47,17,mut)
table(747,332,[295,180],[62,84,84],[['怎么问','胜率'],['问要比较的属性','94.68%'],['把两种问法对调','63.19%']],{hr:1,pt:17,cell:(i,j)=>i&&j?[23,i===1?blue:warm,true]:[]})
tx('胜率只统计单项属性的比较结果。',750,572,475,47,17,blue,true)

page('从五千多件上衣中检索印有乐队名的黑背心','FashionIQ 的 5,241 件上衣里，目标是黑色背心，上面用黄色的字写了乐队名','第 1670 号查询，原始两段描述合并输入。每个检索器都搜全库，各自的分数先标准化再取平均。',[U+'rows.json，i=1670，B003RKKF2I / B00BT0SHEQ。',U+'README.md',C+'真实商品多改与漏改_20261126/实验结果.md'])
cap('t1','参考商品',56,208,310,310,ink,19)
cap('t2','要找的商品',947,196,260,322,ink,19)
center('“黑色，印着黄色的字”',365,198,556,52,20)
center('“黑色，印着乐队名”',365,249,556,52,20)
{
 let m=center('LinCIR',392,340,218,59,19),n=center('第 29 名',686,340,198,59,20,warm,true,peach)
 let u=center('MagicLens',392,416,218,59,19),v=center('第 1 名',686,416,198,59,20,blue,true,pale)
 conn(m,n,false,warm);conn(u,v)
 center('合并分数后排第 4',377,504,544,65,24,blue)
}
center('两路都用完整描述检索。把两路分数标准化后取平均，保留前 20 件。',56,588,1168,60,19,ink)
page('用一个小型神经网络给前 20 件商品重新排序','两句话都提到了颜色和印字，没要求改袖长。我们就用第 21 层的特征比较袖长','用 678 道目标入围的上衣题训练。LinCIR、MagicLens 和千问保持不变。黑背心是开发集例子，开发集用于选训练轮次。',[U+'rows.json，i=1670，guard=0。','experiments/cir_pilot/scripts/top20.py，FIELDS。','experiments/cir_pilot/scripts/transfer_rank.py，build_x、Residual、train。',T+'README.md','提交材料/项目收官/研究汇报版/实验复核/开发集同候选排名.csv，i=1670。'])
{
 pic('t1',57,202,159,189);pic('t2',238,201,139,193)
 center('都是无袖背心',56,406,330,51,18)
 lab('每件衣服用同一个网络打分',426,191,793,20)
 let a=center('14 个输入特征',427,263,236,69,18,ink,true,faint),b=center('隐藏层 16 维',717,263,230,69,18,ink,true,faint),c=center('1 个调整值',1001,263,222,69,18,blue,true,pale)
 conn(a,b);conn(b,c)
 center('两路分数和名次、图文匹配程度、袖长相似度等',420,348,807,48,17,mut,false)
 center('新分数  =  3 × 两路平均分  +  网络算出的调整值',417,416,807,55,19,blue)
 tx('训练时',57,515,147,56,18,mut,true)
 tx('把 20 件的分数放在一起算交叉熵。只更新小网络的 256 个参数。',234,515,990,56,18)
 tx('训练后',57,580,147,58,18,blue,true)
 tx('同一批候选里，这件黑背心从第 4 名升到第 3 名。',234,580,989,58,19,blue,true)
}
page('两次检索的要求不同，模型都把 B 排在了 A 前面','训练从 678 道上衣题扩到 21,944 道服装和自然场景题。八个图库中，七个的平均前五命中率提高了','左图为 What\'sUp 第 19 对，种子 41，只列两张目标图。右侧为种子 41–45 的均值，400 对中有 268 对满足入围条件。',[SC+'实验报告.md，跨域结果。',PH,IC+'，第一节。',I+'results/paired_audit.csv'])
lab('同一张参考图，两次搜索各取前 20 名',58,190,670,20)
;[259,452].forEach((y,i)=>{
 tx(i?'第二问':'第一问',58,y+4,199,46,18,mut,true)
 tx(i?'还要移到左侧':'只换成碗',58,y+55,205,45,18,ink,true)
 tx(i?'应当 B 在 A 前':'应当 A 在 B 前',58,y+107,204,40,15,mut)
 cap('B',i?'B　第 9 名':'B　第 5 名',291,y,191,143,warm,16)
 cap('A',i?'A　第 13 名':'A　第 11 名',534,y,191,143,blue,16)
 center('先于',480,y+43,56,46,14,mut)
})
lab('两次都找到 A、B 的题目共 268 对',774,218,456,16)
tx('87.2%',789,277,432,118,55,warm,true)
tx('两次搜索中，模型都把同一张\n目标图排在另一张前面。',793,401,436,108,19,ink,true)
tx('五次训练平均为 233.6 对',794,540,431,58,18,mut)
page('要求把碗移到左侧时，还需要核对具体位置','两问都要把墨镜换成碗，保留扶手椅。下面三个数只比较物体和原图的位置有多像','What\'sUp 第 19 对。用千问第 21 层的位置向量计算余弦相似度。通用修正的 9 个系数来自人工题，属性修正的 4 个系数来自 288 道合成题。',[PH,IC+'，第三节。',I+'cache/whatsup_public.pt，fields[1]，参考图与 A、B、椅面碗。',I+'signals.py、infer.py、language.py。'])
;['A','B','on'].forEach((id,i)=>{
 let x=56+i*242
 cap(id,['A　碗在右侧','B　碗在左侧','碗在椅面上'][i],x,210,226,169.5,[blue,warm,ink][i],17)
 center(['0.997','0.985','0.979'][i],x,432,226,73,30,[blue,warm,ink][i])
})
lab('第一问　只换成碗',814,191,414,19,blue)
tx('位置越接近原图，得分越高。',814,242,411,59,17)
lab('第二问　还要移到左侧',814,323,413,19,warm)
tx('位置越接近原图，得分越低。\n只看这一项，椅面上的碗得分最高。',814,378,413,88,17)
tx('核对“左侧”',56,522,222,53,18,warm,true)
tx('规则提取英文方位，CLIP 匹配目标短语，千问看单张图判断碗是否在左侧。',283,522,940,53,17.5)
center('最后得分  =  原模型分数  +  文字条件得分  +  各项属性得分',56,589,1168,63,20,ink,true,faint)
page('标准化后，两次都排对的比例从 25.67% 提高到 65.67%','第一行只比较两张目标图的顺序。第一问 A 应该排在 B 前面，第二问 B 应该排在 A 前面',H+'全库前五按三种操作的 1,200 问统计。全部 400 对中，补测平均有 69 对两问都拿第一。',[IC+'，主表与第三节。',I+'results/paired_audit.csv',I+'results/whatsup_scale.json'])
table(56,203,[418,224,247,279],[76,113,105],[['What\'sUp 实拍','原模型','首轮加分','标准化后补测'],['两问顺序都对（268 对）','5.52%','25.67%','65.67%'],['全库前五命中（1,200 问）','58.12%','71.50%','70.92%']],{hi:2,post:3,pt:19,head:18,pad:19,cell:(i,j)=>i&&j?[i===1?31:24,undefined,i===1||j>1]:[]})
tx('首轮',57,522,120,50,18,blue,true);tx('沿用训练时的统一尺度。刚才三只碗的位置相似度最高和最低只差 0.018。',195,522,1007,50,18)
tx('补测',57,581,120,50,18,warm,true);tx('权重不变。每道题用自己的 20 张候选图，把位置、物体等各项分数分别标准化。',195,581,1020,50,18)
page('开头的两道题中，正确图片都从第二名升到了第一名','只换成碗，应该选 A。再加一句“移到左边”，应该选 B','What\'sUp 第 19 对，种子 41。表中只展示这一对的实际名次。首轮两问的第一名都是椅面上的碗。',[PH,I+'results/paired_audit.csv，armchair-03，i=54，j=56。'])
;['ref','A','B','on'].forEach((id,i)=>cap(id,['参考图　右侧墨镜','A　右侧的碗','B　左侧的碗','首轮两次检索的第一名'][i],56+296*i,183,280,210,[ink,blue,warm,ink][i],16))
table(56,463,[357,265,266,280],[52,65,65],[['正确图的名次','原模型','首轮加分','标准化后补测'],['第一问　A 右侧的碗','第 11 名','第 2 名','第 1 名'],['第二问　B 左侧的碗','第 9 名','第 2 名','第 1 名']],{hi:2,post:3,pt:19,head:16,cell:(i,j)=>j===0&&i?[18,i===1?blue:warm,true]:[]})

page('微调后，MA-CIR 的前十命中数增加，CIRCO 的平均精度下降','复现 LinCIR 和 SEARLE-XL 时，MA-CIR 用 100 问试跑，CIRCO 用全部 220 条公开验证题','左表为已多次查看的 MA-CIR 留出集，固定前十。右表只看初检，LoRA 用 292 道开发题训练，CIRCO 允许多张相关图。',[tr+'05_首次实跑结果.md',tr+'06_CIRCO实跑结果.md',C+'语义变化_20261123/进一步研究实测.md',C+'查询编码器微调_20261124/实验结果.md'])
lab('局部复核能否改善同底图排序？',58,196,555,20)
lab('微调后的检索器能否迁移？',667,196,552,20)
table(56,263,[333,224],57,[['MA-CIR，1,621 问','首位命中'],['LinCIR','406'],['加入千问复核','621'],['再加方向和轮廓','793'],['再核对对象变化','876']],{hr:4,pt:17})
table(668,263,[188,184,184],[57,68,68],[['初检方法','MA-CIR 前十','CIRCO 精度'],['LinCIR','1,427','12.27%'],['普通 LoRA','1,557','10.25%']],{pt:17,head:15,pad:11,cell:(i,j)=>i===2&&j?[18,j===1?blue:warm,true]:[]})
tx('CIRCO 使用 mAP@10。\n微调增加了本库覆盖，跨库精度却下降。',668,464,560,93,17,mut)
tx('拍摄角度变化时，背景差异也会进入局部框。固定候选后，可以单独检查排序有没有用对指令。',57,579,1167,63,17.5,blue,true)
page('固定两张候选，交换参考图和修改要求','两问都只改一项。换一张参考图后，同一条指令的正确答案也随之交换','20 个合成场景，每个场景重组两次，共 40 组、160 问。各问独立打分，四问都对才通过。交互模型按场景留一验证。',[C+'交叉四问_20261209/README.md',C+'交叉四问_20261209/results.json，gramophone。'])
cap('g2','候选 A',56,232,167,167,blue);cap('g1','候选 B',241,232,167,167,warm)
tx('两张候选固定。\n每次只给一张参考图\n和一句修改要求。',59,478,347,132,17,mut)
center('参考图',433,197,144,49,16,mut);center('改喇叭',590,197,120,49,16,mut);center('改底座',724,197,120,49,16,mut)
;['g0','g3'].forEach((id,i)=>{
 let y=263+i*183;pic(id,439,y,139,139)
 for(let j=0;j<2;j++)center(i===j?'A':'B',591+j*134,y,120,139,36,i===j?blue:warm)
})
table(859,222,[167,94,104],61,[['方法','单题','整组'],['LinCIR','85','0'],['MagicLens','80','0'],['CLIP4Cir','87','0'],['交互模型','87','4']],{hr:4,pt:15.5,head:15,pad:10})
tx('即使单题都答对 87 问，\n整组表现也有差异。',859,543,360,89,16,mut)
page('六张候选中，只有一本书在扶手椅右侧','把木椅左边的书放在扶手椅右边。下方按物体和位置重排展示全部候选','What\'sUp 第 1 组，48 组共 384 问。两种语序均计分，首位并列算错。分项法使用模板解析、保留项判断和指定值核验。',[X+'README.md',X+'results.json，g00。'])
;['左侧','椅面上','右侧'].forEach((v,j)=>center(v,55+219*j,182,204,45,17,j===2?blue:mut))
;['bookL','bookU','bookR','bottleL','bottleU','bottleR'].forEach((id,i)=>cap(id,['书','书','书，正确','瓶子','瓶子','瓶子'][i],56+219*(i%3),237+201*Math.floor(i/3),204,153,i===2?blue:ink,15))
table(743,193,[243,102,137],55,[['六选一','答对','正确率'],['SEARLE','127','33.07%'],['LinCIR','133','34.64%'],['CLIP4Cir','128','33.33%'],['MagicLens','142','36.98%'],['千问只核对新值','180','46.88%'],['按整句判断','209','54.43%'],['千问分项核对','320','83.33%']],{hr:7,pt:16,head:15,pad:10})
page('双图实验比较取向量的位置，单图实验比较层数','双图实验每次只替换一个解码块输出处的指定向量。单图实验另按家具转换方向分组','按家具转换方向编号分组。0、2、4 校准，1、3、5 核验，各 24 组、96 问，共用 48 张照片。核验时第 21、25、26 层胜率并列。',[P+'README.md，替换层表。',M+'metrics.json，summary.L1–L28 的 cal 和 check。',M+'README.md，第 3 节。'])
lab('双图干预的原首词对数概率增量',56,191,523,18)
table(56,260,[83,157,141,128],56,[['层','第二图','问题末尾','第一图'],['12','+0.373','+0.013','0'],['16','+0.264','+0.097','0'],['21','+0.164','+0.219','0'],['25','+0.124','+0.306','0']],{hi:2,pt:16,head:15,pad:10})
tx('两列图像均替换全部视觉位置。\n第一图不变，替换后增量为零。',57,554,513,88,16,mut)
lab('单图逐层比较胜率（横轴为解码层）',608,191,615,18)
curve(600,247,624,285,curves[0].map((_,i)=>String(i+1)),[['校准组',curves[0],blue],['核验组',curves[1],warm]],.4,1,.15,'0%',12)
tx('校准最高并列取较早层，选第 21 层。\n核验胜率为 94.68%，末层（第 28 层）为 91.90%。',608,541,616,101,16,ink)
page('拆句在合成题上有效，真实上衣更适合保留整句','合成题用 12 个场景训练、8 个场景验收。上衣保留原始英文描述，首位按官方指定商品计','早期四种方法共用各自任务的候选，上衣固定 LinCIR 前十。后续双路重排另按关联商品分组，训练 1,497 问、开发 354 问。',[S,C+'真实商品多改与漏改_20261126/实验结果.md',U+'README.md',T+'README.md','experiments/cir_pilot/scripts/transfer_rank.py'])
lab('在同一打分方式下比较训练前后',56,198,605,18)
table(56,262,[233,171,185],56,[['方法','合成 96 对','上衣 1,851 问'],['原整句模型','59 对','199 问'],['整句追加训练','65 对','219 问'],['拆句固定打分','72 对','125 问'],['拆句再训练','76 对','126 问']],{pt:16,head:15,pad:10,cell:(i,j)=>i===2&&j===2||i===4&&j===1?[17,blue,true,pale]:[]})
tx('合成题要求两问都对，上衣统计首位命中。',57,563,597,65,16,mut)
lab('保留整句后，固定前 20 个名额',694,198,531,18)
tx('1,851 问中目标入围的次数',695,254,523,47,16,mut)
tx('LinCIR  690　 MagicLens  796　 融合  835',694,303,538,54,16.5,blue,true)
tx('用 678 道入围训练题拟合小网络，\n另用 157 道入围开发题选择轮次。',694,386,525,98,17)
tx('14 维输入、隐藏层 16 维、1 个修正量。\n用 3 倍融合分加修正量，计算列表交叉熵。',694,512,536,111,16,mut)
page('裤装前五净增 29 问，换色贡献了 27 问','394 问来自 197 对裤装，每对正反各搜一次。各方法用同一批前 20 名，只有 120 问的目标入围','Fashion200K 裤装，3,072 件商品，种子 41。指令根据标题差异构造。个例取记录 i=332，颜色以标题为准。',[T+'README.md',T+'rows.json，i=332，90417960 / 90416871。',T+'summary.json'])
table(56,212,[292,145,145,145],61,[['排序方法','首位','前五','前二十'],['直接融合','34','69','120'],['只用两路分数和名次','39','78','120'],['去掉属性','52','88','120'],['去掉显式分歧','57','99','120'],['完整模型','51','98','120']],{hr:5,pt:17,head:16})
tx('另有 274 问没入围，重排无法改变这部分结果。',57,592,727,52,17,mut)
lab('换色题占 334 / 394',825,190,400,19)
tx('换色题前五从 66 问增至 93 问。\n其余 60 问中只有 8 问入围。',824,247,405,92,16)
cap('p1','参考商品',836,356,155,188,ink,15);cap('p2','指定商品',1027,356,155,188,blue,15)
tx('红色换黑色，目标从第 10 升至第 1。',803,597,421,49,15,blue,true)
page('八个图库的检索结果和 CIRR 训练集大小的影响','人工跨域版使用 21,944 问。最大混合版加入自动构造题，共 24,617 问，只有 MIT-States 超过人工跨域版','各列为种子 41–45 的全量 R@5 均值。跨域版还调整了领域权重和开发集。相对 678 题版，四库的配对 95% 区间完全高于零。',[SC+'实验报告.md',SC+'results/general/transfer.csv',SC+'results/general/means.csv，CIRR 同源学习曲线。'])
{
 const csv=f=>fs.readFileSync('../../../'+SC+'results/general/'+f+'.csv','utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(','))
 const trans=csv('transfer'),rr=csv('means').filter(r=>/^cirr[0-9]+$/.test(r[0])&&r[2]==='cirrval')
 let data=Object.entries({cirrval:'CIRR',mitval:'MIT-States',macir:'MA-CIR',whatsup:'What\'sUp',zapval:'鞋类',pants:'裤装',skirts:'半身裙',shirt:'衬衫'}).map(([key,label])=>[label,...['old678','human_balanced','all_sources'].map(m=>Number(trans.find(r=>r[0]===m&&r[2]===key)[7]).toFixed(2)+'%')])
 table(56,196,[164,133,164,167],50,[['图库','上衣 678','人工跨域','最大混合'],...data],{pt:15.5,head:15,pad:11,hi:2})
 lab('只用 CIRR 训练时的前五命中率',733,191,489,18)
 curve(718,251,506,265,rr.map(r=>r[1]),[['CIRR',rr.map(r=>+r[7]/100),blue]],.694,.702,.002,'0.0%',11.5)
 tx('训练题数从 678 增至 18,136，\n前五命中率从 69.59% 升至 70.04%。',724,538,500,97,17,ink)
}
page('把两问的加分互换，能通过的从 176 对降到 5.2 对','把四个权重设成一样大，同时保持总和不变，仍能通过 173.6 对。单独学习各项权重的收益很小','左侧为 What\'sUp 事后补测，268 对、五种子均值。交换通用和字段修正之和。右侧用原图重写 150 条英文指令，核对改留操作和新值。',[IC+'，第四节及改写压力测试。',I+'results/common_summary.csv',I+'results/scale_control.csv',I+'results/rewrite/parse.csv',I+'challenge/rewrites.json，i=55。'])
lab('两问的相对次序都正确',56,201,550,19)
table(56,266,[346,199],65,[['补测对照','通过对数'],['学习权重','176.0'],['交换两问的修正分','5.2'],['等权，配平系数总和','173.6'],['等权，逐问配平标准差','183.2']],{pt:17,hr:1,cell:(i,j)=>i===2&&j?[19,warm,true,peach]:[]})
tx('等权配平借用了学习版的系数或分数尺度。',58,598,550,45,15,mut)
lab('换一种说法，规则容易漏掉条件',657,201,565,19)
tx('“Give the bowl the spot the sunglasses had\nrelative to the armchair.”',658,256,565,90,17,blue,true)
tx('意思仍是让碗放在墨镜原来的位置。\n原规则没能完整提取这条指令的要求。',658,354,566,95,17)
table(657,469,[313,253],55,[['解析方式','完整正确 / 150'],['原规则','1'],['规则优先，千问补充','81']],{pt:16,head:15})
if(k!==20)throw Error(k)
fs.writeFileSync('meta.json',JSON.stringify(meta))
await(await PresentationFile.exportPptx(p)).save('raw.pptx')



