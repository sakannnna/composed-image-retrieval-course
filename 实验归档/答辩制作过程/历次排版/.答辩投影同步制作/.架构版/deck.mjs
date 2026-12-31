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
const ti=slot('Title','title',0,rect(56,47,1170,76),st(31,ink,true)),su=slot('Subtitle','subtitle',1,rect(58,128,1166,48),{...st(18,mut),verticalAlignment:'top'}),se=slot('Section','body',2,rect(58,15,1164,34),st(13,blue)),fo=slot('Footnote','body',3,rect(58,661,1115,38),st(11,mut))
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
 k++;s=p.slides.add({layoutId:lay.id});s.background.fill=bg
 const sect=k<=3?'图文组合检索':k<=6?'物品和位置的比较':k<=8?'服装检索和排序网络':k<=12?'位置要求和检索结果':'答疑　'+['微调和迁移','四道对照题','六选一的错误类型','选层方法','两句描述的处理','属性特征的作用','训练数据量','交换分数与等权对照','模型架构','实验演进'][k-13]
 if(k>0)for(let [a,b] of [[ti,title],[su,sub],[se,sect],[fo,foot]])fillLayoutSlot(s,a,b)
 if([12,21,22].includes(k)){const ft=s.shapes.items.find(q=>q.text.toString()===foot);if(ft)ft.position=rect(58,661,k===12?720:905,38)}
 let [brief,cue,say]=talk[k-1];let extra=k>12?brief:(k<7?'第一位':'第二位')+'　'+times[k-1]+'–'+times[k]+'　'+cue
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[say,extra],sources})
 meta.push({title,sub,foot,sources,say,cue,brief,extra})
}
const H='What\'sUp 实拍图库，种子 41–45 分别计分后取均值。'
const night='#0D213B',teal='#05604C',mint='#DCF3EA',sky='#96CAFF'
talk.push(['最终模型架构','从上到下说明三类分数。','如果老师问位置要求是在哪一步加进去的，可以指着下面这条线讲。前二十张图片已经选好了。只换物品时，我们看它跟原图的位置像不像。要移到左边时，还要检查它到底在不在左边。最后把这些分数加回去，重新排这二十张图。'],['实验是怎么一步步做过来的','用于答疑，无需再讲一轮。','一开始我们发现，狗在左边和右边的照片都进了前五。后来就用同一张图问两次，看换个要求，两张照片的顺序会不会跟着变。把物品和位置分开问，在六选一里很有效。换到整个图库，还要先找到合适的候选。最后，我们把位置要求单独拿出来打分，才让更多图片按要求换了顺序。'])
{
 s=p.slides.add({});s.background.fill=night
 const title='图文组合检索',sub='基于属性约束的候选重排'
 let sources=[PH,'提交材料/项目收官/指令响应答辩版/答辩投影版.pdf，第 1 页。']
 let say=talk[0][2].split('。')[0]+'。';talk[0][2]=talk[0][2].slice(say.length)
 const extra='第一位　开场问好后翻到第 1 页。'
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[say,extra],sources})
 meta.push({title,sub,foot:'',sources,say,extra})
 tx('计算机视觉与多媒体信息处理　期末答辩',63,52,592,48,16,sky,true)
 tx(title,55,232,616,122,66,white,true,'left','none','Title')
 tx(sub,62,365,600,66,28,sky,true)
 tx('成员　 成员　 成员　 成员',64,601,590,59,19,white)
 pic('ref',681,0,599,720)
}

page('把墨镜换成碗，碗应该放在哪儿？','同一张参考图，两次搜索只差一句话。','照片来自 What\'sUp 实拍图库。A、B 是两次搜索各自的正确答案。',[PH,IC+'，实拍示例。中文指令按原意简写。'])
;['ref','A','B'].forEach((id,i)=>cap(id,['参考图　墨镜在右侧','A　碗在右侧','B　碗在左侧'][i],56+396*i,189,376,282,[ink,blue,warm][i],18))
tx('第一问',56,529,134,54,17,mut,true)
tx('把墨镜换成碗',214,529,317,54,21,ink,true)
tx('应该选 A',981,529,240,54,21,blue,true,'right')
tx('第二问',56,589,134,54,17,mut,true)
tx('把墨镜换成碗，',214,589,202,54,21,ink,true)
tx('再把碗移到扶手椅左边',420,589,529,54,21,warm,true)
tx('应该选 B',981,589,240,54,21,warm,true,'right')
page("要求在草地左边加一只狗，模型返回了什么？","复现 LinCIR 和 SEARLE-XL 后，我们用千问给 LinCIR 返回的前十张图片重新打分。","MA-CIR 留出集第 0 号查询。重排时只考虑 LinCIR 找到的前十张图片，图中展示其中两张。",[tr+'05_首次实跑结果.md',F+'README.md',F+'same_reference_pairs_review.json，查询 0。',F+'candidate_coverage.json'])
;['dog3','dog1','dog2'].forEach((id,i)=>{
 let x=56+i*396
 pic(id,x,194,376,249)
 center(['参考图','狗在右边','狗在左边'][i],x,448,376,46,19,[ink,warm,blue][i])
 center(['在草地左边加一只狗','初检第 1 名　重排第 5 名','初检第 2 名　重排第 2 名'][i],x,497,376,60,i?19:18,[ink,warm,blue][i],!!i)
})
center('两张图都进了前五名。即使把要求改成在右边加狗，返回同样的五张图也能得分。',56,588,1168,60,18,ink,true,faint)

page("同一张参考图，为什么要问两次？","每组的两道题共用同一张参考图和两个选项。要求变了，正确答案也要变。两次都选对才算通过。","合成测试集包含 8 个场景，共 96 对题目。两组都用同一条规则选图，图中展示的是留声机这一例。",[S,C+'成对训练与新场景验收_20261126/predictions.json，gramophone-0-which-0、gramophone-0-which-1。','experiments/cir_pilot/data/paired_preservation_20261126/manifest.json，gramophone。'])
lab('第一组　第一问改一处，第二问改两处',56,180,663,18)
lab('第二组　每次只改一处',789,180,436,18)
;['g0','g2','g3'].forEach((id,i)=>cap(id,['参考图','A　只换喇叭','B　两处都换'][i],56+222*i,243,204,204,[ink,blue,warm][i],16))
;['g2','g1'].forEach((id,i)=>cap(id,['第一问　换喇叭','第二问　换底座'][i],789+224*i,243,204,204,[blue,warm][i],16))
tx('改一处就选更像原图的，改两处就选差别更大的。',56,502,693,46,17,ink)
tx('白底座更像原图，两次都选它。',787,502,440,46,16,ink)
tx('两次都选对',57,569,225,61,17,mut)
tx('61 / 64 对',219,555,388,83,34,blue,true)
tx('两次都选对',788,569,152,61,17,mut)
tx('0 / 32 对',940,555,277,83,34,warm,true)

page("从六张照片里找出放在扶手椅右边的书","左边是参考图，右边列出六张候选照片中的三张。我们分别判断物品和位置，再把两项得分相加。","What'sUp 实拍六选一，共 384 道题。按整句判断答对 209 道，分开判断答对 320 道。图中列出六张候选中的三张。",[X+'README.md，第一组与主表。',X+'results.json，g00，c8ba832a05802bf8。'])
;['book','bookU','bottleR','bookR'].forEach((id,i)=>{
 let x=56+296*i
 pic(id,x,193,280,210)
 center(['参考图','书在椅面上','瓶子在右边','书在右边'][i],x,407,280,46,18,i===3?blue:ink)
 center(['把书放到扶手椅右边','位置错了','物品错了','两项都对'][i],x,454,280,44,16,[mut,warm,warm,blue][i],i!==0)
})
tx('按整句判断',56,543,305,45,17,mut,true)
tx('图片符合要求吗？',56,588,309,49,18)
tx('54.43%',361,549,243,78,32,ink,true)
tx('分成两个问题',644,543,315,45,17,blue,true)
tx('是书吗？在右边吗？',644,588,328,49,18)
tx('83.33%',973,549,251,78,32,blue,true,'right')

page("只问“第一张图里是什么”，第二张图也会影响回答","同样的 96 道题，千问单独看第一张图答对 63 道。再放入第二张图以后，只答对了 36 道。","图中是另做的 48 组向量替换实验。曲线越高，模型越可能说出单独看第一张图时回答的第一个词。",[P+'README.md，具体替换实验。',P+'intervene.json，g00。',M+'README.md，第一节，96 次对照。'])
{
 const ys=[230,426]
 ;['第一张图','第二张图','问题末尾'].forEach((t,i)=>center(t,[58,239,431][i],179,[158,158,181][i],43,16,i===1?warm:i===2?blue:mut))
 let prompts=[]
 ys.forEach((y,i)=>{
  pic('book',58,y,158,118.5);pic(i?'bottleR':'bookR',239,y,158,118.5)
  center('书',58,y+121,158,42,16,mut)
  center(i?'换成瓶子':'也是书',231,y+121,174,42,16,i?warm:blue)
  prompts.push(center(i?'替换这个向量':'取出向量',431,y+24,181,70,17,blue,true,pale))
 })
 conn(prompts[0],prompts[1],true)
tx('替换问题末尾的向量时，其他位置的向量保持不变。',57,597,585,54,15.5,ink,true)
 tx('同一层',535,350,106,48,15,blue,true)
 lab('替换向量后，原答案首词的对数概率平均增量',663,178,563,17)
 curve(653,239,568,314,['第12层','第16层','第21层','第25层'],[['第二张图的特征',[.373,.264,.164,.124],warm],['问题末尾',[.013,.097,.219,.306],blue]],0,.4,.1)
 tx('第 21、25 层，替换问题末尾的向量影响更大。',656,594,572,60,16,blue,true)
}

page("分开输入图片，用向量相似度比较物品","我们每次只给千问看一张图片，取问题末尾的向量，计算它和参考图向量的余弦相似度。","左图是选层时的一个例子。右表统计另外 24 组的物品和位置比较，共 864 次，平局按半次计。",[M+'README.md，第 3 节。',M+'metrics.json，L21 与 swapped_check。',M+'ranking.json，g00，c8ba832a05802bf8，第 21 层，书 0.988645，瓶子 0.974797。'])
lab('图里是什么物品？',56,188,664,20)
;['book','bookR','bottleR'].forEach((id,i)=>{
 const x=56+i*219
 cap(id,['参考图','另一张书的照片','瓶子的照片'][i],x,261,205,153.75,[ink,blue,warm][i],15.5)
 center(['与参考图的相似度','0.989','0.975'][i],x,470,205,56,i?25:15,[mut,blue,warm][i])
})
tx('参考图里是书。只要另一张书的照片比瓶子的\n照片得分高，这次比较就算正确。',56,550,664,87,18)
lab('用一半题组选层，另一半验证',746,188,478,19)
tx('用 24 组题逐层比较，选出第 21 层。',746,252,478,53,17,mut)
table(746,330,[288,190],[60,74,74],[['另 24 组','比较正确率'],['问要比较的属性','94.68%'],['把两种问法对调','63.19%']],{hr:1,pt:16,head:16,cell:(i,j)=>i&&j?[22,i===1?blue:warm,true]:[]})
tx('例如改问“物品在哪里”，仍按物品\n种类判断书是否排在瓶子前面。',746,550,480,87,16.5,ink)

page("从 5,241 件上衣中找一件黑背心","两句描述说的是同一件衣服。我们把它们合起来，让 LinCIR 和 MagicLens 分别检索整个图库。","FashionIQ 上衣图库，第 1670 号查询。图中为原始描述的中文简写。也有些商品只进了 LinCIR 的前 20 名。",[U+'rows.json，i=1670，B003RKKF2I / B00BT0SHEQ。',U+'README.md',C+'真实商品多改与漏改_20261126/实验结果.md'])
cap('t1','参考图',56,187,224,265,ink,17)
cap('t2','要找的黑背心',994,185,230,283,ink,17)
center('“黑色背心，上面印着黄色的字”',307,184,656,50,19)
center('“黑色背心，印着乐队名”',307,232,656,50,19)
table(317,300,[223,174,237],[51,64,64],[['检索模型','目标排名','能进前 20 名吗？'],['LinCIR','第 29 名','不能'],['MagicLens','第 1 名','能']],{pt:17,head:15,hr:2,cell:(i,j)=>i===1&&j?[18,warm,true]:[]})
tx('把两个模型的分数分别标准化，取平均值，再选前 20 件。',56,549,815,80,18,ink,true)
tx('黑背心排第 4 名',873,548,351,80,24,blue,true,'right')

page("双路检索与残差重排","用户想换颜色和图案，没说要换袖长。我们让网络参考袖长等信息，给排进前 20 名的商品加分或减分。","用正确商品进入前 20 名的 678 道上衣题训练。LinCIR、MagicLens 和千问保持不变，只训练小网络的 256 个参数。",[U+'rows.json，i=1670，guard=0。','experiments/cir_pilot/scripts/top20.py，FIELDS。','experiments/cir_pilot/scripts/transfer_rank.py，build_x、Residual、train。',T+'README.md','提交材料/项目收官/研究汇报版/实验复核/开发集同候选排名.csv，i=1670。'])
{
pic('t1',55,213,105,133);pic('t2',177,213,105,133)
center('参考图',55,350,105,39,15);center('第 4 名',177,350,105,39,15,blue)
center('两件都是无袖',55,391,227,43,16,mut,false)
const m=(t,x,y,w,h,c=blue,f=pale,pt=16)=>center(t,x,y,w,h,pt,c,true,f)
let l=m('LinCIR',315,193,176,57),g=m('MagicLens',315,267,176,57)
let avg=m('两路分别标准化\n取平均分',549,209,207,99,ink,faint)
let base=m('前 20 件\n平均分 × 3',837,209,176,99,ink,faint)
let q=m('千问第 21 层\n比较袖长',315,375,176,96)
let feat=m('14 维输入\n分数、名次、相似度等',526,375,253,96,ink,faint,15.5)
let net=m('16 个隐藏单元\nTanh 激活',820,375,193,96,white,teal,16)
let delta=m('1 个调整值',1060,375,164,96,teal,mint)
let out=m('两项相加\n重新排序',1060,209,164,99,white,night)
conn(l,avg);conn(g,avg);conn(avg,base);conn(base,out)
conn(q,feat);conn(avg,feat,true);conn(feat,net,false,teal);conn(net,delta,false,teal)
s.shapes.connect(delta,out,{kind:'straight',fromSide:'top',toSide:'bottom',line:{style:'solid',fill:teal,width:2.6},tail:{type:'triangle',width:'med',length:'med'}})
tx('训练',56,504,135,55,18,teal,true)
tx('用 softmax 把 20 个得分转成概率。正确商品的概率越低，交叉熵损失越大。',211,504,1009,55,18)
tx('检索结果',56,572,152,56,18,blue,true)
tx('候选商品没变，黑背心从第 4 名升到第 3 名。',211,572,1009,56,21,blue,true)
}
page("扩大训练集后，再试开头的两条指令","训练集从 678 道上衣题扩大到 21,944 道服装和自然场景题。八个图库中有七个的前五命中率提高了。","左侧为 What'sUp 第 19 对，种子 41。右侧为 5 次训练的平均结果，400 对题中有 268 对符合统计条件。",[SC+'实验报告.md，跨域结果。',PH,IC+'，第一节。',I+'results/paired_audit.csv'])
cap('ref','参考图',56,192,221,165.75,ink,16)
cap('A','A　碗在右边',295,192,221,165.75,blue,16)
cap('B','B　碗在左边',534,192,221,165.75,warm,16)
table(56,410,[230,239,236],[68,68],[['只换成碗','第 11 名','第 5 名'],['再移到左边','第 13 名','第 9 名']],{pt:18,head:18,hi:2,cell:(i,j)=>[j?20:16,j===2?warm:ink,!!j,j===2?peach:faint,j?'center':'left']})
tx('第一问应该 A 在前，第二问应该 B 在前。\n实际两次都是 B 在前。',57,558,699,88,17.5,ink,true)
lab('统计了 268 对实拍题',800,206,424,19)
tx('两次搜索的前 20 名里，\n都能找到两张目标图。',800,270,424,90,18,mut)
tx('87.2%',794,370,434,111,53,warm,true)
tx('换了要求，两张目标图的\n先后顺序仍然没变。',800,497,430,103,18,ink,true)

page("要求把碗移到左边时，怎样给位置打分？","分别比较三张图中碗的位置和原图中墨镜的位置。下面的数值越大，位置越相似。","What'sUp 第 19 对。千问第 21 层提供位置向量。9 个通用系数在人工题上拟合，4 个属性系数在 288 道合成题上拟合。",[PH,IC+'，第三节。',I+'cache/whatsup_public.pt，fields[1]，参考图与 A、B、椅面碗。',I+'signals.py、infer.py、language.py。'])
;['A','B','on'].forEach((id,i)=>{
 let x=56+i*242
 cap(id,['A　碗在右边','B　碗在左边','碗在椅面上'][i],x,205,226,169.5,[blue,warm,ink][i],17)
 center(['0.997','0.985','0.979'][i],x,423,226,74,32,[blue,warm,ink][i])
})
lab('第一问　只换成碗',809,183,418,18,blue)
tx('相似度越高，位置得分越高。\nA 的位置和原图最接近。',809,235,418,78,16.5)
lab('第二问　把碗移到左边',809,331,418,18,warm)
tx('给相似度低的图片加分，\n反而会选中椅面上的碗。',809,387,418,85,16.5)
tx('核对具体位置',56,526,246,55,19,warm,true)
tx('从英文指令中提取“左侧”，用 CLIP 计算图片和短语的匹配程度。',319,526,910,55,17)
tx('再让千问单独看每张图，判断碗是否在扶手椅左边。',319,582,909,52,17.5,ink,true)

page("标准化后，两问都排对的比例从 25.67% 升到 65.67%","加上各项得分后，重新排列前 20 张图片。第一行比较 A 和 B 的顺序，第二行统计前五命中率。","What'sUp 实拍图库，5 次训练取平均值。第一行统计两次都检索到 A 和 B 的 268 对题，第二行包含全部 1,200 问。",[IC+'，主表与第三节。',I+'results/paired_audit.csv',I+'results/whatsup_scale.json'])
table(56,199,[418,224,247,279],[68,94,86],[['评测指标','原模型','首轮实验','标准化后补测'],['两问都排对（268 对）','5.52%','25.67%','65.67%'],['前五命中率（1,200 问）','58.12%','71.50%','70.92%']],{hi:2,post:3,pt:19,head:18,pad:19,cell:(i,j)=>i&&j?[i===1?30:24,undefined,i===1||j>1]:[]})
tx('怎样算排对',56,466,215,52,17.5,ink,true)
tx('第一问 A 排在 B 前面，第二问 B 排在 A 前面。其他图片仍可能排第一。',271,466,954,52,17)
tx('首轮实验',56,524,215,52,17.5,blue,true)
tx('位置相似度为 0.997、0.985、0.979，最大差值只有 0.018，很难改变排名。',271,524,954,52,17)
tx('标准化后补测',56,582,215,52,17.5,warm,true)
tx('每次用检索得到的 20 张图，分别对各项分数做标准化。权重保持不变。',271,582,954,52,17)

page("开头的两次检索，正确图片都从第二名升到了第一名","首轮两次都把椅面上的碗排在第一名。标准化后，第一问返回 A，第二问返回 B。","What'sUp 第 19 对，种子 41。整体成绩见上一页。",[PH,I+'results/paired_audit.csv，armchair-03，i=54，j=56。'])
;['ref','A','B','on'].forEach((id,i)=>cap(id,['参考图　墨镜在右侧','A　碗在右边','B　碗在左边','首轮两次都排第一'][i],56+296*i,184,280,210,[ink,blue,warm,ink][i],16))
table(56,459,[342,263,292,271],[55,67,67],[['检索要求','首轮正确图排名','补测正确图排名','前五命中情况'],['只把墨镜换成碗','A　第 2 名','A　第 1 名','均命中'],['还要把碗移到左边','B　第 2 名','B　第 1 名','均命中']],{hi:1,post:2,pt:18,head:16,cell:(i,j)=>j?[i?19:16,undefined,true,undefined,'center']:[]})

tx('模型架构',813,659,156,39,13,blue,true,'right','none','jump22')
tx('实验演进',981,659,163,39,13,blue,true,'right','none','jump23')
page("为什么不直接微调检索模型？","我们微调了 LinCIR，在 MA-CIR 和 CIRCO 两个图库中分别比较微调前后的检索结果。","MA-CIR 留出集有 1,621 问，LoRA 使用 292 道开发题。CIRCO 公开验证集有 220 问，允许多张相关图。",[tr+'05_首次实跑结果.md',tr+'06_CIRCO实跑结果.md',C+'语义变化_20261123/进一步研究实测.md',C+'查询编码器微调_20261124/实验结果.md'])
table(56,212,[307,302,323,236],[76,103,103],[['评测数据','指标','原始 LinCIR','LoRA 微调后'],['MA-CIR','前十命中数','1,427','1,557'],['CIRCO','平均精度 mAP@10','12.27%','10.25%']],{pt:20,head:17,cell:(i,j)=>i&&j===3?[26,i===1?blue:warm,true,i===1?pale:peach]:[]})
tx('微调后，MA-CIR 多了 130 道题命中前十名，CIRCO 的平均精度下降了 2.02 个百分点。',56,520,1168,57,19,ink,true)
tx('后续实验固定检索模型返回的图片，单独比较排序方法。',56,581,1168,55,18,blue,true)

page("留声机为什么要问四次？","固定左边两个选项。每换一张参考图，就分别要求改喇叭颜色和改底座颜色。","共 20 个合成场景，40 组、160 问。四问分别打分，全部答对才算整组通过。交互模型按场景留一验证。",[C+'交叉四问_20261209/README.md',C+'交叉四问_20261209/results.json，gramophone。'])
cap('g2','候选 A',56,232,167,167,blue);cap('g1','候选 B',241,232,167,167,warm)
tx('A 和 B 都只改了一处。\n改的是哪一处，取决于\n右边给出的参考图。',59,478,347,132,17,mut)
center('参考图',433,197,144,49,16,mut);center('改喇叭',590,197,120,49,16,mut);center('改底座',724,197,120,49,16,mut)
;['g0','g3'].forEach((id,i)=>{
 let y=263+i*183;pic(id,439,y,139,139)
 for(let j=0;j<2;j++)center(i===j?'A':'B',591+j*134,y,120,139,36,i===j?blue:warm)
})
table(859,222,[167,94,104],61,[['方法','单题','整组'],['LinCIR','85','0'],['MagicLens','80','0'],['CLIP4Cir','87','0'],['交互模型','87','4']],{hr:4,pt:15.5,head:15,pad:10})
tx('整组通过需要模型同时\n考虑参考图和文字要求。',859,543,360,89,16,mut)

page("六张照片是怎么挑的？","书和瓶子各有三个位置。要求把书移到右边时，选右边的瓶子就把物品也换掉了。","What'sUp 实拍六选一，共 384 问。右表统计额外改变了应保留属性的次数，包括移动物品时换掉物品、换物品时移动位置。",[X+'README.md',X+'results.json，g00。'])
;['左侧','椅面上','右侧'].forEach((v,j)=>center(v,55+219*j,182,204,45,17,j===2?blue:mut))
;['bookL','bookU','bookR','bottleL','bottleU','bottleR'].forEach((id,i)=>cap(id,['书','书','书，正确','瓶子','瓶子','瓶子'][i],56+219*(i%3),237+201*Math.floor(i/3),204,153,i===2?blue:ink,15))
lab('本该保留的属性也变了',752,206,474,19)
table(750,280,[276,198],[71,87,87],[['判断方法','错误次数'],['按整句判断','126 次'],['分别判断两项','32 次']],{hr:2,pt:17,head:16,cell:(i,j)=>i&&j?[25,i===1?warm:blue,true]:[]})
tx('同一批 384 道题，分开核对物品和\n位置后，这类错误减少了 94 次。',752,542,474,95,16.5,ink)

page("为什么用第 21 层？","先用 24 组题逐层比较，成绩并列就取靠前的一层。余下的 24 组题用于验证。","按家具转换方向分组。选层组和验证组各有 96 问，共用 48 张照片。图中展示全部 28 层，表中列出验证并列的三层和末层。",[P+'README.md，替换层表。',M+'metrics.json，summary.L1–L28 的 cal 和 check。',M+'README.md，第 3 节。'])
lab('各层比较单项属性的正确率',56,191,660,18)
curve(56,258,663,299,curves[0].map((_,i)=>String(i+1)),[['选层组',curves[0],blue],['验证组',curves[1],warm]],.4,1,.15,'0%',12)
center('横轴为千问的解码层，纵轴为比较正确率。',56,563,663,69,15,mut,false)
table(760,214,[127,166,171],[66,66,66,66,66],[['层数','选层组','验证组'],...[21,25,26,28].map(n=>['第 '+n+' 层',...curves.slice(0,2).map(z=>(z[n-1]*100).toFixed(2)+'%')])],{hr:1,pt:16,head:15,pad:10})
tx('验证组中，第 21、25、26 层并列。\n两组题有一部分照片是共用的。',762,551,462,87,15.5,mut)

page("为什么把两句商品描述合起来检索？","合成题中每句话只描述一个属性。真实商品的两句描述可能都在说颜色，也可能互相补充。","FashionIQ 上衣共 1,851 问。各方案使用相同的 LinCIR 前十名，按官方目标排第一的次数统计。追加训练使用同一批合成题。",[S,C+'真实商品多改与漏改_20261126/实验结果.md',U+'README.md',T+'README.md','experiments/cir_pilot/scripts/transfer_rank.py'])
cap('t2','同一件黑背心',63,198,209,257,ink,16)
tx('“黑色背心，上面印着黄色的字”\n“黑色背心，印着乐队名”',302,238,357,113,17,ink,true)
tx('两句都提到黑色，第二句还\n说明了衣服上写的是什么。',302,360,355,98,16,mut)
lab('正确商品排第一的题数',682,191,540,19)
table(681,266,[135,140,143,125],[70,85,85],[['评分方式','训练前','训练后','增加'],['整句','199','219','20 题'],['拆句','125','126','1 题']],{hr:1,pt:17,head:15,pad:10,cell:(i,j)=>i&&j===3?[21,undefined,true]:[]})
center('追加训练后，整句模型多答对 20 道题，拆句模型只多答对 1 道。',56,562,1168,72,19,blue,true,pale)

page("去掉属性特征后，裤装检索的结果有什么变化？","在同一批裤装题上，固定每道题的 20 张候选图，去掉属性特征后重新训练。","Fashion200K 裤装共 3,072 件，394 问，种子 41。只有 120 问的目标进入了前二十名。图中换色例子取自第 332 号查询。",[T+'README.md',T+'rows.json，i=332，90417960 / 90416871。',T+'summary.json'])
lab('正确商品进入前五名的题数',56,196,665,19)
table(56,273,[324,192,174],[68,86,86],[['模型','前五命中','前二十命中'],['完整模型','98 题','120 题'],['去掉属性特征','88 题','120 题']],{hr:1,pt:17,head:16,cell:(i,j)=>i&&j===1?[24,undefined,true]:[]})
tx('去掉属性特征后，少了 10 道题命中前五名。',56,549,702,74,18,blue,true)
lab('394 道题中有 334 道要求换颜色',776,196,450,16.5)
cap('p1','参考图',788,263,171,211,ink,16);cap('p2','目标图',1023,263,171,211,blue,16)
tx('例如这道题只要求把红色换成黑色。\n这批题的结果主要反映换色的情况。',774,545,454,89,15.5,mut)

page("只增加训练数据量，前五命中率提高了多少？","左侧实验同时改变了数据构成和开发集。右侧实验只用 CIRR 训练，单独比较训练题数的影响。","左表是 8 个图库的前五命中率，取 5 次训练的平均值。三列训练量分别为 678、21,944 和 24,617 问。右图使用 CIRR 验证集。",[SC+'实验报告.md',SC+'results/general/transfer.csv',SC+'results/general/means.csv，CIRR 同源学习曲线。'])
{
 const csv=f=>fs.readFileSync('../../../../'+SC+'results/general/'+f+'.csv','utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(','))
 const trans=csv('transfer'),rr=csv('means').filter(r=>/^cirr[0-9]+$/.test(r[0])&&r[2]==='cirrval')
 let data=Object.entries({cirrval:'CIRR',mitval:'MIT-States',macir:'MA-CIR',whatsup:'What\'sUp',zapval:'鞋类',pants:'裤装',skirts:'半身裙',shirt:'衬衫'}).map(([key,label])=>[label,...['old678','human_balanced','all_sources'].map(m=>Number(trans.find(r=>r[0]===m&&r[2]===key)[7]).toFixed(2)+'%')])
 table(56,196,[164,133,164,167],50,[['图库','上衣 678','人工跨域','最大混合'],...data],{pt:15.5,head:15,pad:11,hi:2})
 lab('只用 CIRR 训练时的前五命中率',733,191,489,18)
 curve(718,251,506,265,rr.map(r=>r[1]),[['CIRR',rr.map(r=>+r[7]/100),blue]],.694,.702,.002,'0.0%',11.5)
 tx('从 678 题增加到 18,136 题，\n前五命中率提高了 0.45 个百分点。',724,538,500,97,17,blue,true)
}

page("交换两条指令的加分后，模型还能排对吗？","对同一张候选图交换两条指令的加分，再与四个属性系数相等的做法比较。","What'sUp 补测，268 对题，5 次训练取平均值。互换的是通用和属性两项修正分之和。等权对照保持四个系数的总和不变。",[IC+'，第四节及改写压力测试。',I+'results/common_summary.csv',I+'results/scale_control.csv',I+'results/rewrite/parse.csv',I+'challenge/rewrites.json，i=55。'])
table(56,203,[316,593,259],[72,102,102,102],[['实验','怎样改动','两问都排对'],['原来的方法','每条指令用自己算出的分数','176.0 对'],['交换两次的加分','同一张图片，第一问与第二问的加分互换','5.2 对'],['四个系数相等','每条指令仍用自己的分数，系数总和不变','173.6 对']],{hr:1,pt:17,head:17,pad:19,cell:(i,j)=>i?[j===2?24:17,i===2?warm:i===1?blue:ink,j!==1,i===2?peach:undefined,j===2?'right':'left']:[17,ink,true,undefined,j===2?'right':'left']})
tx('交换两问的加分后，能通过的只剩约 5 对。把系数设成一样大，仍能通过约 174 对。',57,594,1167,56,17,ink,true)

page('位置要求怎样影响最终排名？','以“把墨镜换成碗，再移到扶手椅左边”为例。三部分分数相加，只对已入围的 20 张图重新排序。','第 8 页的重排网络沿用扩充训练集后的权重。补测时，属性分按每次检索的 20 张图分别标准化。',[IC+'，第三节。',I+'infer.py、signals.py、adapt.py、language.py。',PH])
{
const node=(t,x,y,w,h,c=ink,f=faint,pt=16)=>center(t,x,y,w,h,pt,c,true,f)
const row=(y,t,v,z,fg,fill)=>{
 let a=node(t,56,y,236,78,fg,fill),b=node(v,341,y,365,78,ink,faint),c=node(z,755,y,233,78,fg,fill)
 conn(a,b,false,fg);conn(b,c,false,fg);return c
}
let b=row(191,'参考图和指令','LinCIR 和 MagicLens\n取前 20 张，再用小网络打分','原模型得分',blue,pale)
let c=row(316,'提取新旧物品和位置','CLIP 比较候选图与\n“碗”“墨镜”“左边”等短语','通用修正分',teal,mint)
let d=row(441,'逐项核对物品和位置','千问比较位置、判断碗在哪边\nCLIP 判断图文是否匹配','属性分',warm,peach)
let end=node('按总分\n重新排序',1055,289,169,132,white,night,17)
for(let [obj,col] of [[b,blue],[c,teal],[d,warm]])conn(obj,end,false,col)
tx('只换物品',56,557,168,59,17,blue,true)
tx('位置越像原图，得分越高。',224,557,377,59,17)
tx('移到左边',621,557,207,59,17,warm,true)
tx('核对碗是否在扶手椅左边。',832,557,395,59,17)
tx('实验演进',982,659,161,39,13,blue,true,'right','none','jump23')
}
page('从检查前五名到比较两次搜索的结果','只要两张图都进了前五，哪怕模型两次都把同一张图排在前面，两道题也都能得分。','最后两行统计 What\'sUp 中两张目标图都进入两次前 20 名的 268 对题。65.67% 来自首轮后的补测。',[IC+'，第一节到第三节。',X+'README.md',M+'metrics.json',U+'README.md',T+'README.md',SC+'results/general/means.csv',S])
{
let last
let ls=[
['dog1','检查前五名','狗在左边和右边的照片\n都进了前五。','同一张图问两次，\n看模型会不会改选另一张。'],
['bookR','分开问物品和位置','找对了书，书却放错了地方。','六选一正确率从 54.43%\n提高到 83.33%。'],
['bottleR','分开输入两张图','两张图一起看，千问更容易\n认错第一张图里的物品。','每次只问一张图，再比较\n第 21 层向量的相似度。'],
['t2','合并两路检索结果','只用 LinCIR，黑背心排第 29 名。','两路合并后排第 4，\n小网络再把它调到第 3。'],
['A','按指令给位置打分','换了指令，87.2% 的题里\n两张图的顺序都没变。','保留位置时跟原图比，\n移动时核对指定的位置。'],
['B','逐项标准化','三张图的位置相似度\n最多只差 0.018。','两问都排对的比例\n从 25.67% 升到 65.67%。']]
tx('实验步骤',187,175,240,44,16,mut,true,'center')
tx('遇到的问题',466,175,354,44,16,mut,true)
tx('改法和结果',844,175,385,44,16,mut,true)
ls.forEach(([id,n,o,r],i)=>{
 let y=219+i*74
 pic(id,58,y,100,57)
 let node=center(n,181,y,245,56,16.5,i===5?white:blue,true,i===5?blue:pale)
 if(last)conn(last,node,true);last=node
 tx(o,460,y,380,56,15,ink)
 tx(r,842,y,390,56,15,i===5?blue:ink,i===5)
})
tx('返回结论',982,659,161,39,13,blue,true,'right','none','jump13')
}
if(k!==22)throw Error(k)
fs.writeFileSync('meta.json',JSON.stringify(meta))
await(await PresentationFile.exportPptx(p)).save('raw.pptx')



