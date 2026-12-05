"""Estimate a diagnostic relative displacement from image features on the bare tabletop."""
import cv2
import numpy as np

from scene_reconstruction.rgbd import deproject, deproject_pixels, project, transform_points
from scene_reconstruction.silhouette import SIDES


def table_displacement(views, planes, controls, output):
    """Match tabletop texture in two plane-rectified images, then compare actual RGB-D coordinates."""
    regions, bounds = [], []
    for side, plane in zip(SIDES, planes):
        view = views[side]
        region = np.zeros(view["depth"].shape, np.uint8)
        cv2.fillPoly(region,[controls[side+"/surface_polygon_xy"].astype(np.int32)],255)
        region[np.logical_or.reduce(list(view["masks"].values()))] = 0
        region = cv2.erode(region, np.ones((13,13),np.uint8))
        _, optical = deproject(region!=0,view["depth"],view["K"])
        xyz = transform_points(optical,view["T"])
        on_table = np.abs(xyz @ plane[:3]+plane[3]) < .005
        bounds.append(np.percentile(xyz[on_table,:2],[.5,99.5],axis=0))
        regions.append(region)
    low = np.min([v[0] for v in bounds],axis=0)
    high = np.max([v[1] for v in bounds],axis=0)
    x,y = np.meshgrid(*(np.arange(a,b,.00065) for a,b in zip(low,high)))
    features,descriptors,maps = [],[],[]
    for side,plane,region in zip(SIDES,planes,regions):
        view = views[side]
        z = -(x*plane[0]+y*plane[1]+plane[3])/plane[2]
        uv,_ = project(view,np.stack([x,y,z],axis=-1).reshape(-1,3))
        uv = np.nan_to_num(uv,nan=-1000).reshape(*x.shape,2).astype(np.float32)
        gray = cv2.cvtColor(view["image"],cv2.COLOR_RGB2GRAY)
        img = cv2.remap(gray,uv,None,cv2.INTER_LINEAR)
        mask = cv2.remap(region,uv,None,cv2.INTER_NEAREST)
        img = cv2.createCLAHE(clipLimit=3.,tileGridSize=(16,16)).apply(img)
        keys,desc = cv2.SIFT_create(contrastThreshold=.008).detectAndCompute(img,mask)
        if desc is None or len(desc)<2:
            return {"status":"insufficient tabletop texture"},None
        features.append(keys)
        descriptors.append(desc)
        maps.append(uv)
    def matches(source,dest):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(source,dest,k=2)
                if m.distance < .8*n.distance}
    ab,ba = matches(*descriptors),matches(*descriptors[::-1])
    pairs = [(i,j) for i,j in ab.items() if ba.get(j)==i]
    if len(pairs)<5:
        return {"mutual_matches":len(pairs),"status":"insufficient matches"},None
    left,right = [np.float32([features[k][p[k]].pt for p in pairs]) for k in (0,1)]
    cv2.setRNGSeed(0)
    _,homography = cv2.findHomography(left,right,cv2.RANSAC,3,maxIters=5000)
    _,affine = cv2.estimateAffine2D(left,right,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=5000)
    if homography is None or affine is None:
        return {"mutual_matches":len(pairs),"status":"no planar consensus"},None
    agree = (homography & affine).ravel()!=0
    if not agree.any():
        return {"mutual_matches":len(pairs),"status":"no shared inliers"},None
    locs,worlds,valid = [],[],np.ones(agree.sum(),bool)
    for side,grid,coords in zip(SIDES,maps,(left[agree],right[agree])):
        view = views[side]
        x,y = np.rint(coords).astype(int).T
        uv = grid[y,x]
        u,v = np.rint(uv).astype(int).T
        depth = view["depth"][v,u]
        locs.append(uv)
        worlds.append(transform_points(deproject_pixels(uv,depth,view["K"]),view["T"]))
        valid &= depth>0
    _,unique = np.unique(np.rint(locs[0]/3).astype(int),axis=0,return_index=True)
    valid &= np.isin(np.arange(len(valid)),unique)
    report = {"mutual_matches":len(pairs),"independent_features":int(valid.sum())}
    if valid.sum()<5:
        return {**report,"status":"insufficient distinct matches with depth"},None
    differences = (worlds[1]-worlds[0])[valid]
    shift = np.median(differences,axis=0)
    report.update(right_minus_left_xyz_mm=np.round(shift*1000,1).tolist(),
                  median_3d_distance_mm=round(float(np.median(np.linalg.norm(differences,axis=1))*1000),1),
                  paired_uv_l_r=np.round(np.hstack(locs)[valid].astype(float),1).tolist())
    sheet=np.hstack([views[s]["image"] for s in SIDES])
    w=views[SIDES[0]]["image"].shape[1]
    for a,b in zip(locs[0][valid],locs[1][valid]):
        a,b=np.rint(a).astype(int),np.rint(b).astype(int)+[w,0]
        cv2.line(sheet,a,b,(0,255,255),1,cv2.LINE_AA)
        for point in (a,b):
            cv2.circle(sheet,point,3,(255,90,30),1,cv2.LINE_AA)
    cv2.imwrite(str(output/"table_matches.png"),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
    return report,shift
