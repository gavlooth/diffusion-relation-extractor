//! Explicit native v8 -> current capacity migration; source bytes and resume are immutable.
use super::*;
const SOURCE_MODEL:&str="multilingual_semantic_relation_soft_diffusion_z16_v8";
pub const CAPACITY_FILE:&str="capacity_growth_migration.json";
const BANK:&str="encoder_bank_projection.weight";
const C:f64=0.8944271909999159;
#[derive(Clone)]
struct Map {shape:Vec<usize>,rows:Vec<usize>,columns:Vec<usize>,scale:f64,initial:Initial}
#[derive(Clone,Copy)]
enum Initial {Zero,One,Varied,NearOne,WaveletBias}
impl Map {
    fn new(old:&[usize],shape:Vec<usize>,scale:f64,initial:Initial)->Self {
        Self {shape,rows:(0..old[0]).collect(),columns:if old.len()==2{(0..old[1]).collect()}else{Vec::new()},scale,initial}
    }
}
fn source_config(mut value:Value)->Result<(Value,RelationExtractorConfig),BundleError>{
    if value["model"]!=SOURCE_MODEL || value["encoder"]["embedding"]["d_model"]!=512
        ||value["encoder"]["backbone"]["d_model"]!=512 ||value["denoiser"]["hidden"]!=512 {
        return Err(invalid("capacity growth requires the explicit native v8 width512 source"));
    }
    let encoder=&mut value["encoder"];
    for field in ["embedding","stream_init"] {encoder[field]["d_model"]=json!(640);}
    let backbone=&mut encoder["backbone"];
    backbone["d_model"]=json!(640);
    for field in ["ohc","readout","relay_init","wavelet","lngram","kron_hola","swiglu"]{backbone[field]["d_model"]=json!(640);}
    for field in ["local_attention","relay_attention"] {backbone[field]["d"]=json!(640);backbone[field]["heads"]=json!(10);}
    backbone["ohc"]["norm_epsilon"]=json!(backbone["ohc"]["norm_epsilon"].as_f64().ok_or_else(||invalid("missing oHC epsilon"))?*0.8);
    backbone["ohc"]["gate_norm_epsilon"]=json!(C*1e-6);
    backbone["readout"]["norm_epsilon"]=json!(backbone["readout"]["epsilon"].as_f64().ok_or_else(||invalid("missing readout epsilon"))?*0.8);
    backbone["wavelet"]["groups"]=json!(10);
    backbone["lngram"]["norm_epsilon"]=json!(backbone["lngram"]["norm_epsilon"].as_f64().ok_or_else(||invalid("missing Lngram epsilon"))?*0.8);
    backbone["swiglu"]["d_ff"]=json!(1536);
    let blocks=backbone["block_configs"].as_array_mut().ok_or_else(||invalid("capacity growth requires explicit block configs"))?;
    if blocks.len()!=20{return Err(invalid("capacity growth requires20 actual encoder blocks"));}
    let expected=["LocalAttention","Wavelet","Lngram","KronHolaBidir","SwiGlu","LocalGlobalRelaySparse","Wavelet","Lngram","KronHolaBidir","SwiGlu","KronHolaBidir","LocalGlobalRelaySparse","LocalGlobalRelaySparse","Wavelet","Lngram","KronHolaBidir","SwiGlu","KronHolaBidir","LocalGlobalRelaySparse","SwiGlu"];
    for(index,block)in blocks.iter_mut().enumerate(){
        let name=expected[index];let object=block.as_object_mut().ok_or_else(||invalid("invalid block config"))?;
        if object.len()!=1||!object.contains_key(name){return Err(invalid(format!("unexpected actual block{index}")));}
        let config=&mut object[name];
        if matches!(name,"LocalAttention"|"LocalGlobalRelaySparse"){
            if config["d"]!=512||config["heads"]!=8||config["head_dim"]!=64{return Err(invalid("unexpected source attention geometry"));}
            config["d"]=json!(640);config["heads"]=json!(10);
        }else{
            if config["d_model"]!=512{return Err(invalid("unexpected source block width"));}config["d_model"]=json!(640);
            match name{
                "Wavelet"=>{if config["groups"]!=8||config["levels"]!=4{return Err(invalid("unexpected source wavelet geometry"));}config["groups"]=json!(10);},
                "Lngram"=>{config["norm_epsilon"]=json!(config["norm_epsilon"].as_f64().ok_or_else(||invalid("missing block Lngram epsilon"))?*0.8);},
                "SwiGlu"=>{let old=if index==19{2048}else{1024};if config["d_ff"]!=old{return Err(invalid("unexpected source FFN width"));}config["d_ff"]=json!(old*3/2);},
                "KronHolaBidir"=>{if config["heads"]!=4||config["key_dim"]!=32||config["value_dim"]!=64{return Err(invalid("unexpected source Kron geometry"));}},
                _=>return Err(invalid("unsupported block")),
            }
        }
    }
    value["model"]=json!(crate::config::TRIPLET_MODEL);
    let config=RelationExtractorConfig::from_bundle_value(value.clone()).map_err(BundleError::Config)?;
    Ok((value,config))
}
fn mapping(tensor:&Tensor)->Result<Option<Map>,BundleError>{
    let n=tensor.name.as_str();let old=tensor.shape.to_vec();
    if !n.starts_with("encoder."){return Ok(None);}
    let make=|shape,scale,initial|Some(Map::new(&old,shape,scale,initial));
    let vector=|scale|make(vec![640],scale,Initial::One);
    if n=="encoder.embedding.table.weight"{return Ok(None);}
    if n=="encoder.embedding.projection.weight"{if old!=[256,512]{return Err(invalid("unexpected embedding projection"));}return Ok(make(vec![256,640],1.0,Initial::Zero));}
    if n.starts_with("encoder.stream_init.")||n.starts_with("encoder.backbone.relay_init."){
        if old.len()!=2||old[1]!=512{return Err(invalid(format!("unexpected stream parameter{n}")));}
        return Ok(make(vec![old[0],640],1.0,if n.ends_with("scales"){Initial::NearOne}else{Initial::Zero}));
    }
    if n.ends_with(".gate_projection.weight") {
        if old.len()!=2||old[0]!=2048{return Err(invalid("unexpected flattened gate projection"));}
        let mut map=Map::new(&old,vec![2560,old[1]],C,Initial::Varied);map.rows=(0..2048).map(|j|j/512*640+j%512).collect();return Ok(Some(map));
    }
    if n.contains(".ohc.stream_norm.")||((n.contains(".early_readout.")||n.contains(".final_readout."))&&n.contains(".norm.")){
        if old!=[512]{return Err(invalid("unexpected full width norm"));}return Ok(vector(C));
    }
    if n.contains(".ohc.")||n.contains(".early_readout.")||n.contains(".final_readout."){return Ok(None);}
    let Some((_,op))=n.split_once(".operator.")else{return Err(invalid(format!("unknown encoder parameter{n}")));};
    let (kind,field)=op.split_once('.').ok_or_else(||invalid("missing operator name"))?;
    match kind {
        "LocalAttention"|"LocalGlobalRelaySparse"=>{
            if field.starts_with("rotary."){return Ok(None);}
            if old.len()==2&&old==[512,512]{return Ok(make(vec![640,640],1.0,if field.starts_with("output.")||field.starts_with("source_output.")||field.starts_with("relay_output."){Initial::Zero}else{Initial::Varied}));}
            if old==[512]{return Ok(make(vec![640],1.0,Initial::Zero));}
        },
        "Wavelet"=>{
            if field=="gate.weight"||field=="gate.bias"{
                let mut map=if field.ends_with("weight"){Map::new(&old,vec![640,50],1.0,Initial::Varied)}else{Map::new(&old,vec![50],1.0,Initial::WaveletBias)};
                let scatter=(0..40).map(|j|j/8*10+j%8).collect();if old.len()==2{if old!=[512,40]{return Err(invalid("unexpected wavelet gate"));}map.columns=scatter;}else{if old!=[40]{return Err(invalid("unexpected wavelet gate bias"));}map.rows=scatter;}return Ok(Some(map));
            }
            if old==[512,512]{return Ok(make(vec![640,640],1.0,if field=="output.weight"{Initial::Zero}else{Initial::Varied}));}
        },
        "Lngram"=>{
            if field.starts_with("tables."){return Ok(None);}
            if field.contains("norm."){if old!=[512]{return Err(invalid("unexpected Lngram norm"));}return Ok(vector(if field.starts_with("query_norm."){1.0}else{C}));}
            if field=="discretizer.weight"&&old==[512,256]{return Ok(make(vec![640,256],1.0,Initial::Varied));}
            if matches!(field,"key.weight"|"value.weight")&&old==[512,512]{return Ok(make(vec![512,640],1.0,Initial::Zero));}
            if matches!(field,"key.bias"|"value.bias")&&old==[512]{return Ok(make(vec![640],1.0,Initial::Zero));}
            if field=="smoothing.weight"&&old==[3,512]{return Ok(make(vec![3,640],1.0,Initial::Zero));}
        },
        "KronHolaBidir"=>{
            if field=="output.weight"&&old==[512,512]{return Ok(make(vec![512,640],1.0,Initial::Zero));}
            if old.len()==2&&old[0]==512&&field.ends_with(".weight"){return Ok(make(vec![640,old[1]],1.0,Initial::Varied));}
            return Ok(None);
        },
        "SwiGlu"=>{
            if old.len()==2&&old[0]==512&&matches!(old[1],1024|2048)&&field.starts_with("gate_value."){return Ok(make(vec![640,old[1]*3/2],1.0,Initial::Varied));}
            if old.len()==2&&matches!(old[0],1024|2048)&&old[1]==512&&field=="output.weight"{return Ok(make(vec![old[0]*3/2,640],1.0,Initial::Zero));}
        },
        _=>{},
    }
    Err(invalid(format!("unrecognized encoder tensor/shape {n}:{old:?}")))
}
fn random(state:&mut u64)->f32{*state=state.wrapping_add(0x9e3779b97f4a7c15);let mut x=*state;x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);x^=x>>31;((x>>40)as f32/(1u32<<24)as f32)*2.0-1.0}
fn transformed(tensor:&Tensor,map:&Map,moment:Option<u32>)->Result<Tensor,BundleError>{
    if tensor.dtype!=DType::F32{return Err(invalid("capacity migration requires native FP32 payloads"));}
    let old=bridge::to_data(tensor).map_err(weights_error)?.iter::<f32>().collect::<Vec<_>>();
    if old.iter().any(|x|!x.is_finite()){return Err(invalid(format!("nonfinite source{}",tensor.name)));}
    let count=map.shape.iter().product();let mut state=tensor.name.bytes().fold(0x482303u64,|a,b|a.wrapping_mul(1099511628211)^b as u64);
    let initial=if moment.is_some(){Initial::Zero}else{map.initial};
    let bound=1.0/(map.shape[0]as f32).sqrt();
    let mut values=match initial{
        Initial::Zero=>vec![0.0;count],Initial::One=>vec![1.0;count],
        Initial::Varied=>(0..count).map(|_|random(&mut state)*bound).collect(),
        Initial::NearOne=>(0..count).map(|_|1.0+random(&mut state)*0.02).collect(),
        Initial::WaveletBias=>(0..count).map(|j|{let p: f32=if j/10==0{0.88}else{0.12};(p/(1.0-p)).ln()+random(&mut state)*0.02}).collect(),
    };
    let factor=moment.map_or(map.scale,|power|map.scale.powi(-(power as i32)));
    if tensor.shape.len()==1{for(j,&value)in old.iter().enumerate(){values[map.rows[j]]=(f64::from(value)*factor)as f32;}}
    else{let old_columns=tensor.shape[1];for(i,row)in old.chunks_exact(old_columns).enumerate(){for(j,&value)in row.iter().enumerate(){values[map.rows[i]*map.shape[1]+map.columns[j]]=(f64::from(value)*factor)as f32;}}}
    Ok(bridge::from_data(TensorData::new(values,map.shape.clone()),tensor.name.clone(),tensor.param_id))
}
fn optimizer(source:&Path,target:&Path,model:&[Tensor],maps:&BTreeMap<u64,Map>,bank:&Tensor)->Result<(),BundleError>{
    let params=parameter_map(model)?;let reader=Reader::from_file_exact(source).map_err(weights_error)?;
    let mut metadata=reader.metadata().clone();let mut scalars=reader.scalars().clone();let mut output=Vec::new();let mut seen=BTreeMap::<u64,BTreeSet<String>>::new();
    for tensor in reader.into_tensors().map_err(weights_error)?{
        let id=tensor.param_id.ok_or_else(||invalid("Adam tensor missing ID"))?;let param=params.get(&id).ok_or_else(||invalid("unknown Adam parameter"))?;
        let prefix=format!("{id}.");let field=tensor.name.strip_prefix(&prefix).ok_or_else(||invalid("Adam path/ID mismatch"))?;
        let power=match field{"momentum.moment_1"=>1,"momentum.moment_2"|"momentum.max_moment_2"=>2,_=>return Err(invalid("unknown Adam moment"))};
        if tensor.shape!=param.shape||tensor.dtype!=param.dtype||!seen.entry(id).or_default().insert(field.into()){return Err(invalid("incompatible/duplicate source Adam moment"));}
        output.push(match maps.get(&id){Some(map)=>transformed(&tensor,map,Some(power))?,None=>tensor});
    }
    for(key,value)in &scalars{let(id,field)=key.split_once('.').ok_or_else(||invalid("invalid Adam scalar"))?;let id=id.parse::<u64>().map_err(invalid)?;let param=params.get(&id).ok_or_else(||invalid("unknown Adam scalar ID"))?;
        match field{"__rank" if usize::try_from(*value).ok()==Some(param.shape.len())=>{},"momentum.time" if usize::try_from(*value).is_ok()=>{},_=>return Err(invalid("invalid Adam clock/rank"))}
    }
    for(id,fields)in &seen{if !fields.contains("momentum.moment_1")||!fields.contains("momentum.moment_2")||!scalars.contains_key(&format!("{id}.__rank"))||!scalars.contains_key(&format!("{id}.momentum.time")){return Err(invalid("incomplete Adam state"));}}
    for(id,path)in &metadata{let key=id.parse::<u64>().map_err(invalid)?;if params.get(&key).map(|t|t.name.as_str())!=Some(path.as_str())||!seen.contains_key(&key){return Err(invalid("Adam metadata mismatch"));}}
    let id=bank.param_id.unwrap();metadata.insert(id.to_string(),BANK.into());scalars.insert(format!("{id}.__rank"),Scalar::from(2usize));scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
    for field in ["momentum.moment_1","momentum.moment_2"]{output.push(bridge::from_data(TensorData::new(vec![0.0_f32;128*512],[128,512]),format!("{id}.{field}"),Some(id)));}
    write_pack(target,output,metadata,scalars)
}
pub(super) fn migrate(source:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    let original=closed_bundle(source)?;let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    if original.phase!=2||original.relation_prior!="uniform"||original.files.iter().any(|f|f.file==CAPACITY_FILE){return Err(invalid("invalid source capacity checkpoint"));}
    let source_value=read_json(&source.join(CONFIG_FILE))?;
    let(value,config)=source_config(source_value.clone())?;
    for(key,expected)in ablation_switches(&config){let expected=if key=="model"{SOURCE_MODEL.into()}else{expected};if original.ablation_switches.get(&key)!=Some(&expected){return Err(invalid(format!("source capacity policy mismatch:{key}")));}}
    let resume=read_resume(source)?;if resume.next_step!=original.optimizer_steps||resume.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder){return Err(invalid("resume source clock/freeze mismatch"));}
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();let old=reader.into_tensors().map_err(weights_error)?;
    let params=parameter_map(&old)?;if old.iter().any(|t|t.name==BANK){return Err(invalid("source already has bank projection"));}
    let mut maps=BTreeMap::new();let mut changes=Vec::new();let mut tensors=Vec::with_capacity(old.len()+1);let mut retained=0usize;
    for tensor in &old{if let Some(map)=mapping(tensor)?{let id=tensor.param_id.ok_or_else(||invalid("changed tensor lacks ID"))?;changes.push(json!({"name":tensor.name,"id":id,"old_shape":tensor.shape,"new_shape":map.shape,"old_parameter_scale":map.scale,"first_moment_scale":1.0/map.scale,"second_moment_scale":1.0/(map.scale*map.scale)}));tensors.push(transformed(tensor,&map,None)?);maps.insert(id,map);}else{tensors.push(tensor.clone());retained+=1;}}
    let id=loop{let id=ParamId::new().val();if !params.contains_key(&id){break id;}};let mut seed=0x4823;
    let bank=bridge::from_data(TensorData::new((0..128*512).map(|_|random(&mut seed)/(128f32).sqrt()).collect::<Vec<_>>(),[128,512]),BANK.into(),Some(id));
    let temporary=new_output(source,target)?;copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE])?;
    optimizer(&source.join(OPTIMIZER_FILE),&temporary.0.join(OPTIMIZER_FILE),&old,&maps,&bank)?;
    tensors.push(bank);write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    write_json(&temporary.0.join(CAPACITY_FILE),&json!({"format":"dre-capacity-growth-migration-1","source_model":SOURCE_MODEL,"target_model":crate::config::TRIPLET_MODEL,"source_manifest_sha256":source_hash,"source_files":original.files,"optimizer_treatment":"retained_ids_clocks_mapped_covector_moments_zero_added_coordinates","unchanged_tensors_exact":retained,"changed_tensors":changes,"new_parameter":BANK,"new_parameter_id":id,"new_moments":0,"new_local_time":0,"expanded_coordinates_clock":"existing per-tensor clock retained","optimizer_trajectory":"not identical; AdamW is not reparameterization invariant","resume_changed_fields":[],"config_changed_fields":["model","encoder dimensions/block descriptors/normalization epsilons"],"proof_scope":"real arithmetic prefix preservation; separate CUDA/native proof required; no quality claim"}))?;
    let mut manifest=original.clone();manifest.ablation_switches.extend(ablation_switches(&config));manifest.ablation_switches.insert("capacity_growth_migration".into(),"dre-capacity-growth-migration-1".into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,CAPACITY_FILE])?;write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;closed_bundle(&temporary.0)?;temporary.sync()?;publish_new_bundle(&temporary.0,target)?;Ok(manifest)
}
