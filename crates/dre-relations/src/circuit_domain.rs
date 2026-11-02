//! Immutable hard-support coordinates. Integer layouts may outlive a round;
//! no source values, probabilities, parameters or autodiff nodes are retained.
use std::sync::Arc;
use burn::prelude::*;
use crate::circuit_leaf_domain::LeafDomain;
use crate::plan::int;

pub(crate) type LeafDomains=[Arc<LeafDomainLayout>;5];

#[derive(Debug)]
pub(crate) struct LeafDomainLayout {
    pub gpu:LeafDomain,
    pub values:Arc<Vec<Arc<Vec<i32>>>>,
    pub batch:usize,
    pub queries:usize,
    pub classes:usize,
    pub table_rows:usize,
}
impl LeafDomainLayout {
    pub fn new(values:Vec<Arc<Vec<i32>>>,batch:usize,queries:usize,classes:usize,table_rows:usize,device:&Device)->Arc<Self> {
        assert_eq!(values.len(),batch*queries);assert!(table_rows==1||table_rows==batch);
        let mut coordinates=Vec::new();let mut owners=Vec::new();let mut offsets=Vec::with_capacity(values.len()+1);
        let mut table_counts=vec![0usize;table_rows*classes];offsets.push(0i32);
        for (owner,allowed) in values.iter().enumerate() {
            assert!(allowed.windows(2).all(|pair|pair[0]<pair[1]));
            let row=if table_rows==1 {0}else{owner/queries};
            for &value in allowed.iter() {
                assert!(value>=0&&(value as usize)<classes);
                coordinates.push(value);owners.push(i32::try_from(owner).expect("leaf owner fits i32"));
                table_counts[row*classes+value as usize]+=1;
            }
            offsets.push(i32::try_from(coordinates.len()).expect("legal leaf points fit i32"));
        }
        let points=coordinates.len();let mut table_offsets=Vec::with_capacity(table_counts.len()+1);table_offsets.push(0i32);
        for count in table_counts {table_offsets.push(i32::try_from(table_offsets.last().copied().unwrap() as usize+count).expect("leaf table points fit i32"));}
        let mut cursor=table_offsets[..table_offsets.len()-1].to_vec();let mut table_points=vec![0i32;points];
        for (point,(&owner,&coordinate)) in owners.iter().zip(&coordinates).enumerate() {
            let row=if table_rows==1 {0}else{owner as usize/queries};let key=row*classes+coordinate as usize;
            let destination=cursor[key] as usize;table_points[destination]=i32::try_from(point).expect("leaf point fits i32");cursor[key]+=1;
        }
        let gpu=LeafDomain {coordinates:int(coordinates,[points],device),owners:int(owners,[points],device),
            owner_offsets:int(offsets,[batch*queries+1],device),
            table_offsets:int(table_offsets,[table_rows*classes+1],device),table_points:int(table_points,[points],device)};
        Arc::new(Self {gpu,values:Arc::new(values),batch,queries,classes,table_rows})
    }
    pub fn select(&self,owners:&[usize],batch:usize,queries:usize,table_rows:usize,device:&Device)->Arc<Self> {
        Self::new(owners.iter().map(|&owner|self.values[owner].clone()).collect(),batch,queries,self.classes,table_rows,device)
    }
    pub fn repeated(&self,copies:usize,device:&Device)->Arc<Self> {
        Self::new(self.values.iter().flat_map(|values|std::iter::repeat_n(values.clone(),copies)).collect(),
            self.batch,self.queries*copies,self.classes,self.table_rows,device)
    }
    pub fn cat_rows(layouts:&[&Self],table_rows:usize,device:&Device)->Arc<Self> {
        let first=layouts[0];assert!(layouts.iter().all(|layout|layout.queries==first.queries&&layout.classes==first.classes));
        let batch=layouts.iter().map(|layout|layout.batch).sum();
        Self::new(layouts.iter().flat_map(|layout|layout.values.iter().cloned()).collect(),batch,first.queries,first.classes,table_rows,device)
    }
}

pub(crate) fn source_domains(query_documents:&Arc<Vec<Arc<Vec<Option<usize>>>>>,
    document_ranges:&Arc<Vec<Arc<Vec<(usize,usize)>>>>,[batch,queries]:[usize;2],none:usize,
    relations:Vec<Arc<Vec<i32>>>,labels:usize,device:&Device)->Arc<LeafDomains> {
    let relation=LeafDomainLayout::new(relations,batch,queries,labels,1,device);
    let missing=Arc::new(vec![i32::try_from(none).expect("NONE fits i32")]);
    let documents=document_ranges.iter().map(|row|row.iter().map(|&(first,last)| {
        Arc::new((first..=last).chain(std::iter::once(none))
            .map(|value|i32::try_from(value).expect("source coordinate fits i32")).collect::<Vec<_>>())
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    let values=query_documents.iter().enumerate().flat_map(|(row,owners)| {
        let row_documents=&documents[row];let missing=&missing;
        owners.iter().map(move |document|document.map_or_else(||missing.clone(),|document|row_documents[document].clone()))
    }).collect();
    let endpoint=LeafDomainLayout::new(values,batch,queries,none+1,batch,device);
    Arc::new([relation,endpoint.clone(),endpoint.clone(),endpoint.clone(),endpoint])
}
