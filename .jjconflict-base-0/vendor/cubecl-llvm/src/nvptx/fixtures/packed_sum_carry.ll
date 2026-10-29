; ModuleID = 'kernel'
source_filename = "kernel"
target triple = "nvptx64-nvidia-cuda"

@cube_shared = external addrspace(3) global [0 x i8], align 8

define ptx_kernel void @reduce_kernel_in_f32_in_size_2_out_f32_out_size_2_acc_f32_b1b86a9a(ptr addrspace(1) noalias readonly %0, ptr addrspace(1) noalias %1, ptr addrspace(1) noalias readonly %2, ptr noalias readonly byval([48 x i8]) align 8 %3) #0 {
entry_block2v1:
  %v219 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %v220 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %v221 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z()
  %v222 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %v223 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %v224 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
  %v225 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %v226 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()
  %v227 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.z()
  %v228 = call i32 @llvm.nvvm.read.ptx.sreg.laneid()
  %v376 = mul i32 %v220, 32
  %v377 = add i32 %v219, %v376
  %v379 = mul i32 %v221, 32
  %v381 = mul i32 %v379, 8
  %v382 = add i32 %v377, %v381
  %v383 = mul i32 %v224, %v225
  %v384 = mul i32 %v383, %v226
  %v385 = mul i32 %v223, %v225
  %v386 = add i32 %v384, %v385
  %v387 = add i32 %v386, %v222
  %v394 = getelementptr inbounds nuw i32, ptr %3, i64 0
  %v395 = load i32, ptr %v394, align 4
  %v398 = getelementptr inbounds nuw i32, ptr %3, i64 1
  %v399 = load i32, ptr %v398, align 4
  %v403 = getelementptr inbounds nuw i32, ptr %3, i64 2
  %v404 = load i32, ptr %v403, align 4
  %v407 = getelementptr inbounds nuw i32, ptr %3, i64 3
  %v408 = load i32, ptr %v407, align 4
  %v411 = getelementptr inbounds nuw i32, ptr %3, i64 7
  %v412 = load i32, ptr %v411, align 4
  %v415 = getelementptr inbounds nuw i32, ptr %3, i64 4
  %v416 = load i32, ptr %v415, align 4
  %v435 = getelementptr inbounds nuw i32, ptr %3, i64 8
  %v436 = load i32, ptr %v435, align 4
  %v437 = add i32 %v436, %v416
  %v439 = add i32 %v437, 0
  %v440 = zext i32 %v439 to i64
  %v441 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v440
  %v442 = load i32, ptr addrspace(1) %v441, align 4
  %v450 = mul i32 %v387, 2
  %v452 = mul i32 %v404, 2
  %v453 = icmp uge i32 %v450, %v452
  br i1 %v453, label %then_block3v1, label %else_block4v1

then_block3v1:                                    ; preds = %entry_block2v1
  br label %if_merge_block21v1

else_block4v1:                                    ; preds = %entry_block2v1
  br label %if_merge_block21v1

if_merge_block21v1:                               ; preds = %else_block4v1, %then_block3v1
  %inv_return_flag_v609 = phi i1 [ true, %else_block4v1 ], [ false, %then_block3v1 ]
  br i1 %inv_return_flag_v609, label %then_block5v1, label %else_block6v1

then_block5v1:                                    ; preds = %if_merge_block21v1
  br label %for_header_block24v1

for_header_block24v1:                             ; preds = %if_merge_block30v1, %then_block5v1
  %v281 = phi i32 [ 0, %then_block5v1 ], [ %v593, %if_merge_block30v1 ]
  %v608 = phi <2 x float> [ zeroinitializer, %then_block5v1 ], [ %v607, %if_merge_block30v1 ]
  %v457 = icmp ult i32 %v281, 2
  br i1 %v457, label %body_block7v1, label %for_exit_block23v1

body_block7v1:                                    ; preds = %for_header_block24v1
  %v49 = phi i32 [ %v281, %for_header_block24v1 ]
  %v458 = add i32 %v450, %v49
  br label %for_header_block26v1

for_header_block26v1:                             ; preds = %body_block8v1, %body_block7v1
  %v284 = phi i32 [ 0, %body_block7v1 ], [ %v502, %body_block8v1 ]
  %v606 = phi i32 [ 0, %body_block7v1 ], [ %v501, %body_block8v1 ]
  %v462 = icmp ult i32 %v284, %v399
  br i1 %v462, label %body_block8v1, label %for_exit_block25v1

body_block8v1:                                    ; preds = %for_header_block26v1
  %v60 = phi i32 [ %v284, %for_header_block26v1 ]
  %v465 = getelementptr inbounds nuw i32, ptr %3, i64 11
  %v466 = load i32, ptr %v465, align 4
  %v467 = add i32 %v466, %v60
  %v469 = add i32 %v467, 0
  %v470 = zext i32 %v469 to i64
  %v471 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v470
  %v472 = load i32, ptr addrspace(1) %v471, align 4
  %v474 = call i32 @llvm.umax.i32(i32 %v472, i32 1)
  %v475 = udiv i32 %v458, %v474
  %v478 = getelementptr inbounds nuw i32, ptr %3, i64 9
  %v479 = load i32, ptr %v478, align 4
  %v480 = add i32 %v479, %v60
  %v482 = add i32 %v480, 0
  %v483 = zext i32 %v482 to i64
  %v484 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v483
  %v485 = load i32, ptr addrspace(1) %v484, align 4
  %v487 = call i32 @llvm.umax.i32(i32 %v485, i32 1)
  %v488 = urem i32 %v475, %v487
  %v491 = getelementptr inbounds nuw i32, ptr %3, i64 10
  %v492 = load i32, ptr %v491, align 4
  %v493 = add i32 %v492, %v60
  %v495 = add i32 %v493, 0
  %v496 = zext i32 %v495 to i64
  %v497 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v496
  %v498 = load i32, ptr addrspace(1) %v497, align 4
  %v499 = mul i32 %v488, %v498
  %v501 = add i32 %v606, %v499
  %v502 = add i32 %v60, 1
  br label %for_header_block26v1

for_exit_block25v1:                               ; preds = %for_header_block26v1
  %v505 = call i32 @llvm.umax.i32(i32 2, i32 1)
  %v506 = udiv i32 %v606, %v505
  %v508 = call i32 @llvm.umax.i32(i32 2, i32 1)
  %v509 = udiv i32 %v442, %v508
  %v516 = add i32 %v509, 256
  %v517 = sub i32 %v516, 1
  %v519 = call i32 @llvm.umax.i32(i32 256, i32 1)
  %v520 = udiv i32 %v517, %v519
  br label %for_header_block28v1

for_header_block28v1:                             ; preds = %body_block9v1, %for_exit_block25v1
  %v287 = phi i32 [ 0, %for_exit_block25v1 ], [ %v539, %body_block9v1 ]
  %v605 = phi <2 x float> [ zeroinitializer, %for_exit_block25v1 ], [ %v538, %body_block9v1 ]
  %v521 = icmp ult i32 %v287, %v520
  br i1 %v521, label %body_block9v1, label %for_exit_block27v1

body_block9v1:                                    ; preds = %for_header_block28v1
  %v99 = phi i32 [ %v287, %for_header_block28v1 ]
  %v522 = mul i32 %v99, 256
  %v523 = add i32 %v522, %v382
  %v525 = add i32 %v523, %v506
  %v526 = icmp ult i32 %v523, %v509
  %v527 = zext i1 %v526 to i32
  %v528 = mul i32 %v525, %v527
  %v529 = zext i32 %v528 to i64
  %v530 = getelementptr inbounds nuw <2 x float>, ptr addrspace(1) %0, i64 %v529
  %v531 = load <2 x float>, ptr addrspace(1) %v530, align 8
  %v534 = insertelement <2 x i1> poison, i1 %v526, i32 0
  %v535 = shufflevector <2 x i1> %v534, <2 x i1> poison, <2 x i32> zeroinitializer
  %v536 = select <2 x i1> %v535, <2 x float> %v531, <2 x float> zeroinitializer
  %v538 = fadd contract <2 x float> %v605, %v536
  %v539 = add i32 %v99, 1
  br label %for_header_block28v1

for_exit_block27v1:                               ; preds = %for_header_block28v1
  %v541 = call i32 @llvm.umin.i32(i32 32, i32 256)
  br label %before_block19v1

before_block19v1:                                 ; preds = %after_block20v1, %for_exit_block27v1
  %v603 = phi i32 [ 1, %for_exit_block27v1 ], [ %v568, %after_block20v1 ]
  %v604 = phi <2 x float> [ %v605, %for_exit_block27v1 ], [ %v565, %after_block20v1 ]
  %v548 = icmp ult i32 %v603, %v541
  br i1 %v548, label %after_block20v1, label %while_exit_block29v1

after_block20v1:                                  ; preds = %before_block19v1
  %v551 = call i32 @llvm.nvvm.activemask()
  %v553 = bitcast <2 x float> %v604 to <2 x i32>
  %v556 = extractelement <2 x i32> %v553, i32 0
  %v557 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 %v551, i32 %v556, i32 %v603, i32 31)
  %v558 = insertelement <2 x i32> poison, i32 %v557, i32 0
  %v560 = extractelement <2 x i32> %v553, i32 1
  %v561 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 %v551, i32 %v560, i32 %v603, i32 31)
  %v562 = insertelement <2 x i32> %v558, i32 %v561, i32 1
  %v563 = bitcast <2 x i32> %v562 to <2 x float>
  %v565 = fadd contract <2 x float> %v604, %v563
  %v568 = mul i32 %v603, 2
  br label %before_block19v1

while_exit_block29v1:                             ; preds = %before_block19v1
  %v573 = zext i32 %v220 to i64
  %v574 = getelementptr inbounds nuw <2 x float>, ptr addrspacecast (ptr addrspace(3) @cube_shared to ptr), i64 %v573
  store <2 x float> %v604, ptr %v574, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %v580 = icmp eq i32 %v220, 0
  br i1 %v580, label %then_block10v1, label %else_block11v1

then_block10v1:                                   ; preds = %while_exit_block29v1
  br label %for_header_block32v1

for_header_block32v1:                             ; preds = %body_block12v1, %then_block10v1
  %v290 = phi i32 [ 0, %then_block10v1 ], [ %v587, %body_block12v1 ]
  %v602 = phi <2 x float> [ zeroinitializer, %then_block10v1 ], [ %v586, %body_block12v1 ]
  %v581 = icmp ult i32 %v290, 8
  br i1 %v581, label %body_block12v1, label %for_exit_block31v1

body_block12v1:                                   ; preds = %for_header_block32v1
  %v150 = phi i32 [ %v290, %for_header_block32v1 ]
  %v582 = zext i32 %v150 to i64
  %v583 = getelementptr inbounds nuw <2 x float>, ptr addrspacecast (ptr addrspace(3) @cube_shared to ptr), i64 %v582
  %v584 = load <2 x float>, ptr %v583, align 8
  %v586 = fadd contract <2 x float> %v602, %v584
  %v587 = add i32 %v150, 1
  br label %for_header_block32v1

for_exit_block31v1:                               ; preds = %for_header_block32v1
  %v590 = call float @llvm.vector.reduce.fadd.v2f32(float 0.000000e+00, <2 x float> %v602)
  %v592 = insertelement <2 x float> %v608, float %v590, i32 %v49
  br label %if_merge_block30v1

else_block11v1:                                   ; preds = %while_exit_block29v1
  br label %if_merge_block30v1

if_merge_block30v1:                               ; preds = %else_block11v1, %for_exit_block31v1
  %v607 = phi <2 x float> [ %v608, %else_block11v1 ], [ %v592, %for_exit_block31v1 ]
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %v593 = add i32 %v49, 1
  br label %for_header_block24v1

for_exit_block23v1:                               ; preds = %for_header_block24v1
  %v594 = icmp eq i32 %v220, 0
  br i1 %v594, label %then_block13v1, label %else_block14v1

then_block13v1:                                   ; preds = %for_exit_block23v1
  %v597 = icmp ult i32 %v387, %v404
  br i1 %v597, label %then_block15v1, label %else_block16v1

then_block15v1:                                   ; preds = %then_block13v1
  %v598 = icmp ult i32 %v387, %v412
  br i1 %v598, label %then_block17v1, label %else_block18v1

then_block17v1:                                   ; preds = %then_block15v1
  %v599 = zext i32 %v387 to i64
  %v600 = getelementptr inbounds nuw <2 x float>, ptr addrspace(1) %1, i64 %v599
  store <2 x float> %v608, ptr addrspace(1) %v600, align 8
  br label %if_merge_block35v1

else_block18v1:                                   ; preds = %then_block15v1
  br label %if_merge_block35v1

if_merge_block35v1:                               ; preds = %else_block18v1, %then_block17v1
  br label %if_merge_block34v1

else_block16v1:                                   ; preds = %then_block13v1
  br label %if_merge_block34v1

if_merge_block34v1:                               ; preds = %else_block16v1, %if_merge_block35v1
  br label %if_merge_block33v1

else_block14v1:                                   ; preds = %for_exit_block23v1
  br label %if_merge_block33v1

if_merge_block33v1:                               ; preds = %else_block14v1, %if_merge_block34v1
  br label %if_merge_block22v1

else_block6v1:                                    ; preds = %if_merge_block21v1
  br label %if_merge_block22v1

if_merge_block22v1:                               ; preds = %else_block6v1, %if_merge_block33v1
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.y() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 64) i32 @llvm.nvvm.read.ptx.sreg.tid.z() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.z() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 1, 65536) i32 @llvm.nvvm.read.ptx.sreg.nctaid.y() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 1, 65536) i32 @llvm.nvvm.read.ptx.sreg.nctaid.z() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 32) i32 @llvm.nvvm.read.ptx.sreg.laneid() #1

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umax.i32(i32, i32) #2

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umin.i32(i32, i32) #2

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #3

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.activemask() #4

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32) #4

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.vector.reduce.fadd.v2f32(float, <2 x float>) #2

attributes #0 = { "nvvm.reqntid"="32,8,1" "target-cpu"="sm_121a" }
attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { convergent nocallback nounwind }
attributes #4 = { convergent nocallback nounwind memory(inaccessiblemem: readwrite) }
