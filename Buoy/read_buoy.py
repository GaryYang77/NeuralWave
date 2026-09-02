import xarray as xr
import numpy as np
from matplotlib.pyplot import *


ds =   xr.open_dataset('buoy_swh_grid.nc')
mask = np.sum(ds.buoy_mask,axis=0).values



pcolor(ds.longitude,ds.latitude,mask)

#查找最大值的ij号，然后取出swh
i,j = np.where(mask == np.max(mask))
ds.swh.isel(latitude=i,longitude=j).plot()

#获取cartopy岸线
import cartopy.feature as cfeature
import cartopy.crs as ccrs


ax = axes(projection=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND)
ax.add_feature(cfeature.COASTLINE)
ax.add_feature(cfeature.BORDERS)
ax.add_feature(cfeature.LAKES)
ax.add_feature(cfeature.RIVERS)
#绘制台湾周边的岸线图，并放大swh到子区域。
[xx,yy]=np.meshgrid(ds.longitude,ds.latitude)
ax.scatter(xx[mask!=0],yy[mask!=0],c=mask[mask!=0],transform=ccrs.PlateCarree())
ax.set_extent([116,125,20,30])
show()
